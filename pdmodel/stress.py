"""Point-in-time (PIT) macro overlay and macroeconomic stress testing.

The champion is an origination scorecard: it ranks borrowers but has no view of the economy.
The overlay links its output to the macro conditions each loan lived through:

    logit(PIT PD) = c0 + c1 * logit(scorecard PD) + c2 * du + c3 * hpa

du  = change in US unemployment over the 12-month window (pp)
hpa = state house price growth over the window (fraction)

Stress testing applies scenario values of (du, hpa) to the most recent book. The overlay is
fitted on vintages before the out-of-time windows; if that sample has no downturn, the
stress sensitivities are extrapolated and the check MAC-02 says so.

Level vs sensitivity: c2, c3 come from the full cycle (incl. 2005-13), but older vintages carry
underwriting risk the scorecard does not see (low-doc, 2006-07 lending), which inflates c0. The
intercept is therefore re-anchored on the calibration sample: borrow the cycle sensitivities,
take the level from recent data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

from pdmodel import metrics as m

MACRO = ("du", "hpa")
EXPECTED_SIGN = {"du": 1, "hpa": -1}  # more unemployment -> more default; rising prices -> less


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


class MacroOverlay:
    def __init__(self, champion):
        self.champion = champion
        self.lr = LogisticRegression(C=1e6, max_iter=2000)
        self.coef: pd.Series | None = None
        self.shift = 0.0

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        z = _logit(self.champion.predict_pd_raw(df))
        return np.column_stack([z, df["du"].to_numpy(float), df["hpa"].to_numpy(float)])

    def fit(self, df: pd.DataFrame, target: str) -> MacroOverlay:
        self.lr.fit(self._X(df), df[target])
        self.coef = pd.Series(
            [self.lr.intercept_[0], *self.lr.coef_[0]], index=["intercept", "scorecard_logit", *MACRO])
        return self

    def anchor(self, df: pd.DataFrame, target: str) -> MacroOverlay:
        """Shift the intercept so the mean PIT PD on df equals its observed default rate."""
        z, dr = self.lr.decision_function(self._X(df)), df[target].mean()
        self.shift = brentq(lambda s: (1 / (1 + np.exp(-(z + s)))).mean() - dr, -15, 15)
        self.coef["intercept"] += self.shift
        self.coef["level_shift"] = self.shift
        return self

    def predict_pd(self, df: pd.DataFrame, du: float | None = None, hpa: float | None = None) -> np.ndarray:
        d = df
        if du is not None or hpa is not None:
            d = df.copy()
            if du is not None:
                d["du"] = du
            if hpa is not None:
                d["hpa"] = hpa
        return 1 / (1 + np.exp(-(self.lr.decision_function(self._X(d)) + self.shift)))


def _in_window(df: pd.DataFrame, col: str, lo: str, hi: str) -> pd.Series:
    return (df[col] >= lo) & (df[col] <= hi)


def run_stress(res, df: pd.DataFrame, settings) -> None:
    """Fit the overlay, evaluate it out of time, run scenarios; adds checks and tables to res."""
    cfg, th = settings.model, settings.thresholds
    champ, samples = res.artefacts["champion"], res.artefacts["samples"]
    ok_macro = df["du"].notna() & df["hpa"].notna()
    fit = df[_in_window(df, cfg.date_col, *cfg.macro_fit) & ok_macro]
    if len(fit) < 1_000 or fit[cfg.target].sum() < 30:
        res.artefacts["stress_note"] = (
            f"Macro overlay not fitted: {len(fit)} loans / {int(fit[cfg.target].sum())} defaults with macro "
            f"data in the fit window {cfg.macro_fit}.")
        return

    overlay = MacroOverlay(champ).fit(fit, cfg.target)
    cal = samples.get("calib")
    if cal is not None:
        cal = cal[cal["du"].notna() & cal["hpa"].notna()]
        if len(cal) and cal[cfg.target].sum() > 0:
            overlay.anchor(cal, cfg.target)
    res.artefacts["overlay"] = overlay
    fit_years = sorted(fit[cfg.date_col].str[:4].unique())
    res.artefacts["overlay_fit_info"] = (len(fit), int(fit[cfg.target].sum()), fit_years[0], fit_years[-1])
    res.tables["overlay_coefficients"] = overlay.coef.rename("coef").to_frame()

    wrong = [v for v, sgn in EXPECTED_SIGN.items() if np.sign(overlay.coef[v]) != sgn]
    res.add("MAC-01", "Conceptual Soundness", "Macro coefficients with counter-intuitive sign"
            + (f" ({', '.join(wrong)})" if wrong else ""), float(len(wrong)), "== 0",
            "GREEN" if not wrong else "RED")

    by_q = fit.groupby(cfg.date_col)["du"].mean()
    worst_q, worst_du = by_q.idxmax(), float(by_q.max())
    res.add("MAC-02", "Conceptual Soundness",
            f"Downturn in overlay fit sample: largest avg unemployment rise ({worst_q})", worst_du,
            f">= {th.downturn_du_min} pp, else stress sensitivities are extrapolated",
            "GREEN" if worst_du >= th.downturn_du_min else "AMBER")

    # Out-of-time: TTC (recalibrated) PD vs PIT PD with realised macro
    rows = []
    for k in res.artefacts["eval_names"]:
        d = samples[k][samples[k]["du"].notna() & samples[k]["hpa"].notna()]
        if d.empty:
            continue
        y = d[cfg.target].to_numpy()
        p_ttc, p_pit = champ.predict_pd(d), overlay.predict_pd(d)
        rows.append({"sample": k, "n": len(d), "avg_du_pp": d["du"].mean(), "avg_hpa": d["hpa"].mean(),
                     "default_rate": y.mean(), "O/E_ttc": m.oe_ratio(y, p_ttc), "O/E_pit": m.oe_ratio(y, p_pit),
                     "AUC_ttc": m.auc(y, p_ttc), "AUC_pit": m.auc(y, p_pit)})
    comp = pd.DataFrame(rows).set_index("sample")
    res.tables["pit_vs_ttc"] = comp
    for k in res.artefacts["oot_names"]:
        if k in comp.index:
            oe = float(comp.loc[k, "O/E_pit"])
            res.add(f"MAC-OE-{k}", "Outcomes Analysis", f"O/E with PIT overlay, realised macro ({k})", oe,
                    f"GREEN {th.oe_green[0]}-{th.oe_green[1]}, AMBER {th.oe_amber[0]}-{th.oe_amber[1]}",
                    m.band_status(oe, th.oe_green, th.oe_amber))

    # Scenarios on the most recent book (last OOT segment)
    book_name = res.artefacts["oot_names"][-1]
    book = samples[book_name]
    base_pd = None
    srows = []
    for name, du, hpa in cfg.scenarios:
        pd_ = float(overlay.predict_pd(book, du=du, hpa=hpa).mean())
        base_pd = pd_ if base_pd is None else base_pd
        srows.append({"scenario": name, "du_pp": du, "hpa": hpa, "avg_pd": pd_,
                      "defaults_per_10k_loans": pd_ * 1e4, "multiple_of_baseline": pd_ / base_pd})
    stress = pd.DataFrame(srows).set_index("scenario")
    res.tables["stress"] = stress
    res.artefacts["stress_book"] = (book_name, len(book))
    breaks = int((np.diff(stress["avg_pd"].to_numpy()) < 0).sum())
    res.add("MAC-03", "Outcomes Analysis", "Scenario PDs not increasing with severity", float(breaks), "== 0",
            "GREEN" if breaks == 0 else "RED")

    grid = np.linspace(-0.30, 0.06, 19)
    res.artefacts["stress_grid"] = {
        du: (grid, np.array([overlay.predict_pd(book, du=du, hpa=h).mean() for h in grid]))
        for du in (0.0, 2.5, 5.5)
    }

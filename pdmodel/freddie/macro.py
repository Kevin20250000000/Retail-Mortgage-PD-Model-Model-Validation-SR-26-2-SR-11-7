"""Spread at origination (SATO) from the Freddie Mac PMMS 30-year rate (FRED series MORTGAGE30US).

The note rate mixes two things: the market rate level when the loan was made, and the
borrower-specific risk premium. Only the second is borrower risk. Across 2014-2023 the
market level swung from ~3% to ~7%, so a model trained on the raw rate scores whole vintages
as safer or riskier for reasons unrelated to the borrower. SATO = note rate - market rate
in the origination month removes the market level.

Download: fred.stlouisfed.org -> search MORTGAGE30US -> Download -> CSV -> save as
data/raw/MORTGAGE30US.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PMMS_FILE = "MORTGAGE30US.csv"


def load_pmms(raw_dir: Path) -> pd.Series:
    """Monthly average PMMS rate indexed by YYYYMM (int)."""
    path = Path(raw_dir) / PMMS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the FRED series MORTGAGE30US as CSV and save it there "
            "(needed for the SATO feature)."
        )
    df = pd.read_csv(path)
    date_col = next(c for c in df.columns if c.lower() in ("observation_date", "date"))
    rate = pd.to_numeric(df["MORTGAGE30US"], errors="coerce")
    d = pd.to_datetime(df[date_col])
    s = pd.Series(rate.to_numpy(), index=d.dt.year * 100 + d.dt.month).dropna()
    return s.groupby(level=0).mean()


def origination_month(first_payment_date: pd.Series) -> pd.Series:
    """First payment is normally due in the second month after the note date."""
    idx = (first_payment_date // 100) * 12 + (first_payment_date % 100 - 1) - 2
    return (idx // 12) * 100 + idx % 12 + 1


def add_sato(df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    pmms = load_pmms(raw_dir)
    month = origination_month(df["first_payment_date"].astype("int64"))
    market = month.map(pmms)
    missing = int(market.isna().sum())
    if missing:
        months = sorted(month[market.isna()].unique())[:5]
        raise ValueError(f"PMMS rate missing for {missing} loans (e.g. months {months}); "
                         "download the full MORTGAGE30US history.")
    out = df.copy()
    out["pmms_rate"] = market.to_numpy()
    out["sato"] = np.round(out["orig_rate"] - out["pmms_rate"], 4)
    return out


# --------------------------------------------------------------------------------------
# Macro drivers for the point-in-time (PIT) overlay and stress testing
# --------------------------------------------------------------------------------------
# Each loan gets the macro conditions it actually lived through in its 12-month window:
#   du  = average US unemployment rate over the window minus the rate in the origination month
#   hpa = state house price growth from the origination quarter to the window-end quarter
# Download:
#   fred.stlouisfed.org -> UNRATE -> Download -> CSV           -> data/raw/UNRATE.csv
#   fhfa.gov House Price Index datasets -> All-Transactions Indexes, States (HPI_AT_state.csv)
#                                                               -> data/raw/HPI_AT_state.csv
UNRATE_FILE = "UNRATE.csv"
HPI_FILE = "HPI_AT_state.csv"


def macro_files_present(raw_dir: Path) -> bool:
    return (Path(raw_dir) / UNRATE_FILE).exists() and (Path(raw_dir) / HPI_FILE).exists()


def load_unrate(raw_dir: Path) -> pd.Series:
    """Monthly US unemployment rate (%) indexed by YYYYMM."""
    df = pd.read_csv(Path(raw_dir) / UNRATE_FILE)
    date_col = next(c for c in df.columns if c.lower() in ("observation_date", "date"))
    d = pd.to_datetime(df[date_col])
    s = pd.Series(pd.to_numeric(df["UNRATE"], errors="coerce").to_numpy(), index=d.dt.year * 100 + d.dt.month)
    return s.dropna().groupby(level=0).mean()


def load_state_hpi(raw_dir: Path) -> pd.Series:
    """FHFA all-transactions state HPI, indexed by (state, year*10 + quarter).

    The FHFA file has no header: state, year, quarter, index (a header row is tolerated).
    A national 'US' series (mean across states) is added as a fallback for missing states.
    """
    df = pd.read_csv(Path(raw_dir) / HPI_FILE, header=None)
    if not str(df.iloc[0, 1]).strip().isdigit():  # header row present
        df = df.iloc[1:]
    df = df.iloc[:, :4]
    df.columns = ["state", "year", "qtr", "hpi"]
    df["state"] = df["state"].astype(str).str.strip()
    df["key"] = pd.to_numeric(df["year"]) * 10 + pd.to_numeric(df["qtr"])
    df["hpi"] = pd.to_numeric(df["hpi"], errors="coerce")
    df = df.dropna(subset=["hpi"])
    us = df.groupby("key")["hpi"].mean().rename("hpi").reset_index().assign(state="US")
    df = pd.concat([df[["state", "key", "hpi"]], us[["state", "key", "hpi"]]])
    return df.set_index(["state", "key"])["hpi"].sort_index()


def _shift_month(yyyymm: pd.Series, k: int) -> pd.Series:
    idx = (yyyymm // 100) * 12 + (yyyymm % 100 - 1) + k
    return (idx // 12) * 100 + idx % 12 + 1


def _quarter_key(yyyymm: pd.Series) -> pd.Series:
    return (yyyymm // 100) * 10 + ((yyyymm % 100) - 1) // 3 + 1


def add_macro(df: pd.DataFrame, raw_dir: Path, window: int = 12) -> pd.DataFrame:
    """Add du (pp) and hpa (fraction) realised over each loan's 12-month window."""
    unrate, hpi = load_unrate(raw_dir), load_state_hpi(raw_dir)
    fpd = df["first_payment_date"].astype("int64")
    orig_m = origination_month(fpd)
    u0 = orig_m.map(unrate)
    u_window = pd.concat([_shift_month(fpd, k).map(unrate) for k in range(window)], axis=1).mean(axis=1, skipna=False)

    states = df["state"].astype(str).str.strip() if "state" in df.columns else pd.Series("US", index=df.index)
    known = set(hpi.index.get_level_values(0))
    states = states.where(states.isin(known), "US")
    q0, q1 = _quarter_key(orig_m), _quarter_key(_shift_month(fpd, window - 1))
    h0 = pd.Series(hpi.reindex(list(zip(states, q0, strict=True))).to_numpy(), index=df.index)
    h1 = pd.Series(hpi.reindex(list(zip(states, q1, strict=True))).to_numpy(), index=df.index)

    out = df.copy()
    out["du"] = (u_window - u0).round(4)
    out["hpa"] = (h1 / h0 - 1).round(5)
    return out

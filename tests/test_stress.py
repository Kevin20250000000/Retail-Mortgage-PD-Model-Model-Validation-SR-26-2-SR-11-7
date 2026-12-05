"""Macro overlay and stress testing: known-answer tests and macro data mapping."""

import numpy as np
import pandas as pd
import pytest

from pdmodel.config import FREDDIE_SETTINGS, make_rng
from pdmodel.freddie.macro import add_macro, load_state_hpi
from pdmodel.model import PDScorecard
from pdmodel.stress import MacroOverlay


def _book(rng, n, du, hpa):
    fico = rng.normal(740, 50, n)
    df = pd.DataFrame({"fico": fico, "dti": rng.normal(35, 9, n), "ltv": rng.normal(78, 12, n),
                       "sato": rng.normal(0, 0.4, n), "orig_upb": rng.normal(250_000, 80_000, n),
                       "num_borrowers": rng.choice([1.0, 2.0], n), "occupancy": "P", "loan_purpose": "P",
                       "first_time_buyer": "N", "property_type": "SF", "channel": "R", "du": du, "hpa": hpa})
    z = -5.0 - 0.03 * (fico - 740) + 0.35 * df["du"] - 6.0 * df["hpa"]
    df["default_12m"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df


def test_overlay_recovers_macro_effects_and_stress_is_monotonic():
    rng = make_rng(31)
    n = 80_000
    du = rng.choice([-0.5, 0.0, 1.0, 3.0, 5.0], n)
    hpa = rng.choice([-0.15, -0.05, 0.03, 0.08], n)
    df = _book(rng, n, du, hpa)
    champ = PDScorecard(FREDDIE_SETTINGS.model).fit(df)
    ov = MacroOverlay(champ).fit(df, "default_12m")
    assert ov.coef["du"] == pytest.approx(0.35, abs=0.12)
    assert ov.coef["hpa"] == pytest.approx(-6.0, abs=2.0)
    pds = [ov.predict_pd(df, du=d, hpa=h).mean() for _, d, h in FREDDIE_SETTINGS.model.scenarios]
    assert all(b > a for a, b in zip(pds, pds[1:], strict=False))


def test_macro_mapping_uses_window_and_state(tmp_path):
    (tmp_path / "UNRATE.csv").write_text(
        "observation_date,UNRATE\n" + "\n".join(
            f"2019-{mm:02d}-01,{4.0 if mm <= 3 else 6.0}" for mm in range(1, 13)) + "\n"
        + "\n".join(f"2020-{mm:02d}-01,6.0" for mm in range(1, 13)) + "\n")
    (tmp_path / "HPI_AT_state.csv").write_text(
        "NJ,2019,1,100\nNJ,2019,2,101\nNJ,2019,3,102\nNJ,2019,4,103\nNJ,2020,1,110\nNJ,2020,2,111\n"
        "CA,2019,1,200\nCA,2019,2,200\nCA,2019,3,200\nCA,2019,4,200\nCA,2020,1,180\nCA,2020,2,180\n")
    # First payment 2019-03 -> origination 2019-01 (Q1); window 2019-03..2020-02, ends Q1 2020
    df = pd.DataFrame({"first_payment_date": [201903, 201903, 201903], "state": ["NJ", "CA", "PR"]})
    out = add_macro(df, tmp_path)
    assert out["du"].iloc[0] == pytest.approx((1 * 4.0 + 11 * 6.0) / 12 - 4.0, abs=1e-3)
    assert out["hpa"].iloc[0] == pytest.approx(110 / 100 - 1)
    assert out["hpa"].iloc[1] == pytest.approx(180 / 200 - 1)
    assert out["hpa"].iloc[2] == pytest.approx((110 + 180) / (100 + 200) - 1, abs=1e-4)  # unknown state -> US mean


def test_hpi_file_with_header_is_accepted(tmp_path):
    (tmp_path / "HPI_AT_state.csv").write_text("state,yr,qtr,index_nsa\nNJ,2019,1,100\n")
    assert load_state_hpi(tmp_path).loc[("NJ", 20191)] == 100

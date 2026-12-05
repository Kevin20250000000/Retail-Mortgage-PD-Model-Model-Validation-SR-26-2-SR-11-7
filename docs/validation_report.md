# Model Validation Report: Retail Mortgage 12-Month PD Scorecard

| | |
|---|---|
| Model | Freddie Mac agency fixed-rate mortgage, 12-month PD at origination (WoE logistic scorecard) |
| Validation type | Initial validation, aligned to SR 26-2 (supersedes SR 11-7) |
| Data | Freddie Mac Single-Family Loan-Level sample files, 2005–2023 vintages |
| Outcome | **Approved with conditions** (simulated validation) |

Every number below is produced by `python -m pdmodel.run --source freddie` and checked against
an approved baseline in CI. Check IDs (e.g. CAL-OE) refer to the generated HTML report.

## 1. Executive summary

The scorecard ranks 12-month default risk well (AUC 0.79–0.81 outside the pandemic) and is
stable (score PSI < 0.05 in every out-of-time window). The main weakness is the PD level:
2022–23 defaults are about **2.5x** what the model predicts. A macro (point-in-time) overlay
shows the gap is **not** macro-driven; it reflects a borrower-population shift in the
rate-hiking cycle. Re-anchoring the PD level on 2022 cuts the 2023 gap to 1.35x. The macro
overlay passes conceptual soundness and is approved for **relative stress testing only**.

| Finding | Severity | Status |
|---|---|---|
| 2022–23 PD underestimated about 2.5x (CAL-OE, CAL-JEF, CAL-GRADE) | High | Level re-anchoring; redevelop at next review |
| Discrimination lower for 2019–21 vintages, AUC 0.68 (OA-DECAY) | Medium | Limitation; monitor separately |
| Macro overlay fails PIT forecasting under COVID forbearance (MAC-OE) | Medium | Use restricted to relative stress testing |
| Residual 1.35x gap after re-anchoring (REM-01) | Medium | Re-anchor annually |
| SATO distribution shift in 2022–23, CSI 0.42 (MON-CSI) | Low | Quarterly monitoring |
| Conservative bias on 2014–17, O/E 0.66 (CAL-OE-test) | Low | Accepted (conservative) |

## 2. Model overview and intended use

- **Intended use:** ranking 12-month default risk of newly originated agency fixed-rate mortgages.
- **Out of scope:** loss forecasting, lifetime PD, HARP / relief refinances, non-agency or seasoned loans.
- **Default:** 90+ DPD, REO acquisition or credit-loss zero balance within 12 months of first
  payment. Forbearance and disaster delinquencies are excluded; right-censored loans dropped.
- **Features:** FICO, DTI, LTV, SATO (note rate minus PMMS), loan amount, number of borrowers,
  occupancy, purpose, first-time buyer, property type, channel.
- **Samples:** development 2014–17, calibration 2018, out-of-time 2019 / 2020–21 / 2022–23.
  479,467 loans and 1,000 defaults after exclusions. Macro overlay fitted on 2005–2018 vintages.

## 3. Conceptual soundness

- WoE binning is monotonic for all numeric features (CS-03); no wrong-sign coefficients (CS-02);
  max VIF 1.12 (CS-05); no counter-intuitive sensitivity responses (CS-04).
- Validation in run 1 found two design flaws, both remediated: the raw note rate drifted with
  the rate cycle (CSI 3.1, score PSI red), replaced by SATO; CLTV and MI % duplicated LTV and
  produced a wrong-sign coefficient, so both were dropped.
- Challenger (gradient boosting) does not beat the champion: AUC gap −0.008 (BM-01), so the
  simpler, explainable scorecard is justified.

## 4. Outcomes analysis

| | Test 2014–17 | Calib 2018 | OOT 2019 | OOT 2020–21 | OOT 2022–23 |
|---|---|---|---|---|---|
| AUC | 0.81 | 0.79 | 0.68 | 0.68 | 0.79 |
| O/E (recalibrated on 2018) | 0.66 | 1.02 | 1.06 | 1.16 | **2.50** |

- Recalibration slope on 2018 is 0.93 (CAL-SLOPE, green): the risk spread holds; only the level moves.
- Rank ordering by grade holds in all out-of-time data (CAL-RANK), but 8 grades are
  significantly under-predicted on pooled OOT (CAL-GRADE), driven by 2022–23.
- 2022–23: Jeffreys p ≈ 2e-60. Underestimation is statistically certain, not noise.
- Pandemic vintages: AUC drops to 0.68. Defaults in 2020–21 were driven by an external shock
  and forbearance policy, which origination attributes cannot predict.

## 5. Macro overlay and stress testing

`logit(PIT PD) = c0 + c1·logit(scorecard PD) + c2·Δunemployment + c3·state HPA`.
Sensitivities (c2, c3) are fitted on the full cycle including 2008; the level (c0) is
re-anchored on 2018 because older vintages carry underwriting risk the scorecard cannot see.

| Check | Result | Reading |
|---|---|---|
| MAC-01 coefficient signs | Correct | Unemployment up → PD up; house prices up → PD down |
| MAC-02 downturn in fit sample | +2.49pp (2008Q3) | Stress sensitivities are estimated, not extrapolated |
| MAC-OE 2019 | 0.14 | 12-month window runs into 2020: unemployment spiked, forbearance held defaults down |
| MAC-OE 2020–21 | 0.42 | Same cause |
| MAC-OE 2022–23 | 2.30 | Low unemployment, rising prices: macro cannot explain the 2.5x gap |
| MAC-03 scenario monotonicity | Pass | PD rises from baseline to Fed 2026 severely adverse |

**Conclusion.** The overlay is conceptually sound and suitable for ranking scenarios and
measuring relative stress multiples. It is not reliable for point-in-time forecasting when
policy support breaks the historical unemployment–default link.

## 6. Remediation test

Intercept re-anchored so average PD matches the 2022 default rate; ranking unchanged.
Tested on 2023: **O/E 1.35** (REM-01, amber). The residual matches the rise in the observed
default rate from 0.36% (2022) to 0.48% (2023): a one-year level fix lags a rising trend.

## 7. Ongoing monitoring

Quarterly: O/E and Jeffreys test by vintage, score PSI, characteristic CSI (SATO in particular),
pandemic-era vintages reported separately. Triggers: O/E outside 0.80–1.25, PSI > 0.10, CSI > 0.25.

## 8. Limitations

- Sample files (50,000 loans per vintage); agency fixed-rate loans only.
- Binomial tests assume independent defaults; correlated defaults make them over-reject.
- 12-month PD only: no lifetime PD, LGD or EAD.

## 9. Conclusion and conditions

**Approved with conditions** for risk ranking at origination:

1. Re-anchor the PD level on the latest full year before any loss-forecasting use; redevelop
   with 2019–23 vintages and rate-environment features at the next review (by 2027-03-31).
2. Macro overlay approved for relative stress testing only, not PIT PD forecasting.
3. Quarterly monitoring of O/E by vintage, score PSI and SATO CSI.
4. Pandemic-affected vintages reported separately.

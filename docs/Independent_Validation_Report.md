# Independent Validation Report
## Retail Credit Card PD Model — SR 11-7 Framework — v0.1 (starter draft)

*Write this as if you were a validator in Model Risk Management who did not
build the model. Your job is to challenge it, not to sell it.*

### 1. Scope and approach
Validation covers conceptual soundness, outcomes analysis and benchmarking,
per SR 11-7. Evidence: outputs/validation_metrics.json,
outputs/calibration_deciles.csv, calibration_curve.png, ks_curve.png.

### 2. Conceptual soundness
Is logistic regression + WOE appropriate for this portfolio?
Are the features economically sensible (sign of coefficients vs. intuition)?
Is the default definition consistent? Would you approve the CCF and LGD
assumptions? Challenge at least the macro-overlay beta.

### 3. Outcomes analysis
- Discrimination: report test AUC / KS / Gini and judge against
  typical acceptance ranges (e.g. KS > 0.30 for retail scorecards).
- Calibration: use calibration_deciles.csv: which deciles deviate,
  by how many percentage points; is the model conservative or aggressive?
- Stability: interpret the PSI value using the thresholds printed
  in validation_metrics.json.

### 4. Benchmarking
Compare champion vs. XGBoost challenger vs. naive PAY_0 benchmark.
If the challenger wins materially, explain why the champion should still
(or should not) be approved: interpretability, stability, governance.

### 5. Findings
| # | Severity | Finding | Recommendation |
|---|----------|---------|----------------|
| F1 |  | e.g. LGD is assumed, not estimated | Estimate LGD when recovery data is available; keep sensitivity range in reporting |
| F2 |  |  | |

### 6. Conclusion
Approve / approve with conditions / reject, and why.

### 7. ML challenger review (added with the ML extension)
Evidence: outputs/sequence_metrics.json, outputs/monotone_xgb_metrics.json,
outputs/shap_importance.csv, outputs/reason_codes_sample.csv,
outputs/ml_extension_results.md.
Judge the challengers as a validator: the GRU sequence model
(test AUC 0.764) does not beat unconstrained XGBoost (0.780) at this data
scale; the monotonicity-constrained variant trades ~1.5 AUC points for
directionally guaranteed behaviour. State whether either challenger earns
promotion over the scorecard champion, what explainability evidence you
require (SHAP consistency with IV ranking, reason-code quality), and what
additional data would change your conclusion.

# Independent Validation Report
## Retail Credit Card PD Model, SR 11-7 Framework

### 1. Scope and approach
Validation covers conceptual soundness, outcomes analysis and benchmarking,
per SR 11-7, written from the standpoint of a validator who did not build
the model. Evidence: outputs/validation_metrics.json,
outputs/calibration_deciles.csv, outputs/pd_metrics.json,
outputs/woe_iv.csv, calibration_curve.png, ks_curve.png. The ML challengers
are reviewed separately in section 7, and post-deployment monitoring is
documented in docs/Ongoing_Monitoring_Report.md.

### 2. Conceptual soundness

**Model form.** A logistic-regression scorecard on WoE-transformed features
is an appropriate champion for a retail credit-card portfolio. It is the
industry-standard form for behavioural scorecards, it is transparent at the
level of individual characteristics, and it produces adverse-action reason
codes directly from scorecard points. WoE binning (10 quantile bins, fitted
on the development sample only, so there is no leakage into the hold-out)
absorbs monotone nonlinearity in each characteristic and is robust to
outliers. The known costs of the form are accepted and visible in the
results: the model is linear in log-odds, so it cannot represent
interactions between characteristics, and quantile binning discards
within-bin information and is not optimised for risk homogeneity. Finding F1
is the measurable consequence of the first limitation.

**Features and direction.** The information-value ranking is economically
sensible. Recent delinquency dominates: PAY_0 (IV 0.878), worst delinquency
over six months, max_delinq (0.807), months with 2+ months delay, n_severe
(0.696), and months with any delay, n_delinq (0.695). The lagged repayment
statuses decay in the expected recency gradient, PAY_2 (0.553) down to
PAY_6 (0.299), which is the pattern a validator wants to see: fresher
behaviour carries more signal. Credit limit (0.197) has WoE increasing in
the limit, so higher-limit accounts score as safer, consistent with limit
assignment reflecting prior underwriting. Payment ratio (0.186), average
utilisation (0.125), bill trend (0.122) and current utilisation (0.076) all
carry signal in the expected direction, and AGE (0.019) is weak. Two
concerns are recorded. First, the delinquency block (PAY_0 to PAY_6,
max_delinq, n_delinq, n_severe) measures one underlying behaviour several
times over, so the characteristics are highly collinear; individual
coefficients should not be over-interpreted, and the block effectively
receives a large combined weight. Second, SEX, EDUCATION and MARRIAGE enter
as dummy variables. In a production setting these are protected-class or
proxy characteristics, and their use would require a fair-lending review,
disparate-impact testing and, for sex and marital status, almost certainly
removal. They are tolerable in a development exercise on public data and
would not be approved for live use as specified.

**Default definition.** The target is default in the month following the
six-month observation window (April to September 2005 behaviour, default
observed the next month). The definition is applied consistently, but it is
a one-month horizon, not a 90-days-past-due regulatory definition and not a
12-month Basel-style PD. Any use that needs a longer horizon, including the
lifetime extension in the stress module, is an extrapolation from this
definition and is documented as such.

**Assumed parameters.** Three inputs to the loss calculation are assumptions,
not estimates, and none is approved as more than that. The credit conversion
factor is a flat 50% of undrawn limit for every account, with no
segmentation by utilisation or delinquency, although drawdown behaviour
before default is known to differ across those segments. LGD is a scenario
parameter (70% / 85% / 95%) because the dataset has no recovery data. The
macro overlay beta of 0.25, the shift in PD log-odds per percentage point of
unemployment above baseline, is an illustrative value, not an estimated
satellite model, and every stress number scales with it. These are findings
F2 and F3. Sensitivity reporting around all three is a condition of use.

**Data representativeness.** The development data are 30,000 Taiwanese
credit-card accounts from 2005. They support a methods exercise and nothing
more; the portfolio is not representative of any current book. The
development and hold-out samples are a stratified random split (21,000 /
9,000, seed 42), so there is no out-of-time sample and temporal stability is
untested. This limits every stability claim in section 3.

### 3. Outcomes analysis

**Discrimination.** On the hold-out sample the champion achieves AUC 0.759,
Gini 0.519 and KS 0.404. KS is comfortably above the 0.30 level typically
used as a minimum acceptance threshold for retail scorecards. The gap to
development performance (AUC 0.770) is about one AUC point, which indicates
limited overfitting. Judgement: discrimination is adequate for a
behavioural scorecard built on six months of history, not strong. The model
ranks risk credibly and leaves measurable signal on the table, as the
benchmarking in section 4 shows.

**Calibration.** Calibration-in-the-large is excellent: mean predicted PD on
the hold-out sample is 22.1% against an observed default rate of 22.1%. The
miscalibration is local, not global. Deciles 1 to 5 are within 0.7
percentage points of observed rates. Decile 6 predicts 14.9% against 17.7%
observed and decile 7 predicts 18.6% against 21.8%, a systematic
underprediction of about 3 percentage points in the mid-risk band, while
deciles 8 to 10 overpredict mildly, by 1.0 to 1.7 percentage points. The
Brier score is 0.142 and the largest absolute decile deviation is 3.1
percentage points. The model is therefore neither globally conservative nor
globally aggressive; its predicted PD gradient is too flat through the
middle of the risk distribution, which is the signature of a linear model
missing interaction effects in that segment. This is finding F1, rated
moderate, with recalibration and an interim provisioning overlay as the
required remediation.

**Stability.** The population stability index of the PD distribution,
development versus hold-out, is 0.002, far below the 0.10 threshold for a
stable population (0.10 to 0.25 watch, above 0.25 significant shift). This
result should not be over-read: with a stratified random split of one
snapshot, a near-zero PSI is expected by construction and evidences only
that the split was clean. PSI earns its keep in production, comparing each
new scoring batch against the development distribution over time, which is
the design documented in the ongoing monitoring report.

### 4. Benchmarking

Two benchmarks bound the champion from below and above. A naive logistic
model on PAY_0 alone, the most recent repayment status, achieves test AUC
0.682. The full scorecard adds about 7.7 AUC points over that single
characteristic, which justifies its complexity: the additional
characteristics and engineered features earn their place. The XGBoost
challenger, trained on the raw features, achieves test AUC 0.780 and KS
0.425, about 2.1 AUC points above the champion. That margin is material. It
is direct evidence that nonlinearities and interactions exist in this data
that the scorecard form cannot capture, and it corroborates the mechanism
proposed for the mid-band calibration failure in finding F1.

The challenger is not, on this evidence, a reason to replace the champion.
Its development-to-hold-out AUC gap is about 5.3 points (0.833 to 0.780),
against about 1.1 points for the scorecard, so it is the more
overfitting-prone of the two at this sample size. The scorecard offers
characteristic-level transparency, stable and monotone responses through
WoE binning, and adverse-action reason codes that fall out of the points
table, all of which carry real governance and regulatory value in retail
credit. A two-point AUC margin does not yet outweigh those advantages. It
does, however, set the terms of continued approval: the gap must be tracked
at each revalidation, the champion must be recalibrated per finding F1 so
the comparison is not against a miscalibrated incumbent, and if the margin
widens on out-of-time data the promotion question must be reopened. The
monotonicity-constrained XGBoost reviewed in section 7, which keeps most of
the challenger gain while guaranteeing directionally sane responses, is the
form in which a future promotion case would most plausibly be made.

### 5. Findings
| # | Severity | Finding | Recommendation |
|---|----------|---------|----------------|
| F1 | Moderate | Calibration: systematic underprediction in the mid-risk band. On the test sample (9,000 accounts, 900 per PD decile), decile 6 predicts 14.9% against an observed default rate of 17.7%, and decile 7 predicts 18.6% against 21.8%, an underprediction of about 3 percentage points in each. With 900 accounts per decile the standard error of the observed rate is about 1.3 percentage points, so both gaps exceed two standard errors and point in the same direction in adjacent deciles; this is systematic, not sampling noise. Deciles 1 to 5 are well calibrated (within 0.7 percentage points) and deciles 8 to 10 overpredict mildly (1.0 to 1.7 percentage points). The likely cause is structural: the scorecard is linear in log-odds over WoE-binned features, so nonlinear interactions in the mid-risk segment, for example moderate delinquency combined with high utilisation, receive too little weight. The XGBoost challenger's higher AUC (0.780 vs 0.759) is independent evidence that such nonlinearity exists. The mid-risk band is where approval and pricing cutoffs typically sit, so underprediction there understates expected credit loss where it matters most. | Recalibrate on a holdout sample (Platt scaling, isotonic regression, or logistic recalibration of intercept and slope); add interaction terms or finer WoE binning for the mid-risk segment, or consider segmented models; until the recalibrated model passes an out-of-time retest, apply a conservative overlay to the mid-risk band in provisioning use and monitor calibration by decile monthly. |
| F2 | Moderate | LGD and CCF are assumed, not estimated. LGD enters as scenario parameters (70% / 85% / 95%) because the dataset contains no recovery data, and EAD applies an assumed 50% credit conversion factor to undrawn limits. Expected-loss figures therefore inherit these assumptions directly. | Estimate LGD and CCF when recovery and drawdown data are available; until then keep the sensitivity range in all reporting and document both parameters as model limitations with approved-use restrictions. |
| F3 | Low | The macro overlay sensitivity (beta = 0.25, the shift in PD log-odds per percentage point of unemployment above baseline) is an assumed, illustrative value, not an estimated satellite model. Stress results scale linearly with this choice. | Estimate the satellite relationship on historical default and macro data when available; in the interim report stress results over a beta sensitivity range and record the parameter as expert judgment. |

### 6. Conclusion
Approve with conditions. Discrimination is adequate for a retail scorecard (test AUC 0.759, KS 0.404, above the typical KS > 0.30 acceptance range) and the score distribution is stable (PSI 0.002, well below the 0.10 threshold, though with a random train/test split this is expected and production monitoring over time is where PSI earns its keep). Calibration is good at the low end but shows a systematic mid-risk underprediction (finding F1) that must be remediated: approval is conditional on recalibration and a passing out-of-time retest, with an interim conservative overlay for provisioning in the affected band. The XGBoost challenger (AUC 0.780) does not by itself justify replacing the champion, given the scorecard's interpretability, stability and governance advantages, but its margin is treated as evidence for the nonlinearity behind F1 rather than dismissed. Findings F2 and F3 are accepted as documented limitations, with sensitivity reporting required wherever LGD, CCF or the macro beta drive the output.

### 7. ML challenger review
Evidence: outputs/sequence_metrics.json, outputs/monotone_xgb_metrics.json,
outputs/shap_importance.csv, outputs/reason_codes_sample.csv,
outputs/ml_extension_results.md. All figures are on the same 9,000-account
hold-out sample as the champion.

**GRU sequence challenger.** A gated recurrent unit model trained on the raw
six-month behavioural sequence achieves test AUC 0.764, Gini 0.527 and KS
0.397. It beats the champion on AUC by about half a point but not on KS, and
it does not beat unconstrained XGBoost (0.780). Its best validation AUC
during training was 0.782, so the validation-to-test gap of about 1.8 points
also points to estimation variance at this scale. The judgement is that the
result is expected rather than disappointing: 30,000 accounts with six
monthly steps is small data for deep learning, and the hand-engineered
features in the scorecard already compress most of the sequence signal. The
conclusion would be revisited with transaction-level sequences, longer
behavioural histories, or a materially larger portfolio, which is where
sequence models earn their keep. On current evidence the GRU earns no
promotion and adds the highest validation and explainability burden of the
models reviewed.

**Monotonicity-constrained XGBoost.** Constraining the direction of response
for the economically signed characteristics (delinquency, utilisation and
average utilisation non-decreasing in PD; credit limit and payment ratio
non-increasing) gives test AUC 0.765, Gini 0.530 and KS 0.405. The cost
against unconstrained XGBoost is about 1.5 AUC points, which is the
measurable price of guaranteed directionally sane behaviour, and the model
still sits about 0.6 AUC points above the champion with essentially equal
KS. From a validation standpoint this is the most credible challenger: it
keeps part of the nonlinear gain identified in section 4 while removing the
failure mode validators and regulators object to most in tree models,
perverse local responses to risk drivers.

**Explainability evidence.** SHAP global importance for the constrained model
ranks max_delinq first (mean absolute SHAP 0.398), then PAY_0 (0.374),
LIMIT_BAL (0.204), bill_trend (0.182) and pay_ratio (0.139). This is
consistent with the WoE information-value ranking at the top, where PAY_0,
max_delinq, LIMIT_BAL and pay_ratio are also leading characteristics, and
that agreement between two very different importance measures is a genuine
consistency check. Two divergences are noted. bill_trend ranks fourth by
SHAP but only thirteenth by IV (0.122), which suggests the tree model uses
it through interactions or nonlinearity that a univariate measure cannot see,
and this should be understood before any promotion. Conversely n_severe and
n_delinq carry high IV (0.696 and 0.695) but modest SHAP values (0.100 and
0.033), because correlated delinquency characteristics split attribution
among themselves; SHAP rankings within a collinear block should not be read
as individual importance. Adverse-action reason codes are generated for the
20 highest-PD accounts and are dominated by recent and worst delinquency,
which is what an ECOA review expects to see, but the plain-language mapping
is incomplete: bill_trend and AGE still print as raw feature names. That gap
must close before the codes could be used on real applicants.

**Promotion judgement.** Neither challenger earns promotion over the
scorecard champion at this time. The GRU does not clear the performance bar.
The constrained XGBoost is the only serious candidate, and its case is not
yet complete: calibration and PSI evidence has not been produced for either
challenger, so they cannot be judged on the same footing as the champion;
the reason-code mapping is unfinished; the demographic characteristics
flagged in section 2 are still in the feature set; and the champion itself
is awaiting the recalibration required by finding F1, so today's comparison
is against a miscalibrated incumbent. The conditions for reopening the
question are challenger calibration and stability results, complete reason
codes, a fair-lending review of the feature set, and an out-of-time sample
on which the constrained model's margin over a recalibrated champion can be
tested. Until then both challengers remain what they are good at being:
benchmarks that quantify what the champion's form costs.

# Model Development Document
## Retail Credit Card PD / LGD / EAD Model

Documentation aligned with the expectations of SR 11-7. Independent
challenge of the model is recorded in docs/Independent_Validation_Report.md,
and post-deployment monitoring in docs/Ongoing_Monitoring_Report.md.

### 1. Purpose and use
The model estimates probability of default (PD), loss given default (LGD)
and exposure at default (EAD) for a retail credit-card portfolio, for use in
expected-loss measurement (CECL-style) and stress testing (CCAR-style).
It is a development exercise on public data and is not used for real lending
decisions.

### 2. Data
- Source: UCI Machine Learning Repository #350, "Default of Credit Card
  Clients" (Yeh & Lien, 2009), 30,000 Taiwanese credit-card accounts with
  April to September 2005 behaviour and default observed the following
  month. Overall default rate 22.1% (data/processed/data_profile.json).
  Amounts are NT$ as in the source data.
- Development sample: 21,000 accounts (70%); hold-out: 9,000 (30%),
  stratified on the target, seed 42. Default rates are 22.12% in both
  samples. There is no out-of-time sample; the split is random within one
  snapshot.
- Data-quality findings: the file has no missing values, but it contains
  undocumented category codes, handled in src/01_data_prep.py. EDUCATION
  codes 0, 5 and 6 (345 accounts: 14, 280 and 51 respectively) are grouped
  with code 4, "others". MARRIAGE code 0 (54 accounts) is grouped with code
  3, "others". Repayment status code -2, "no consumption", is floored at -1,
  "paid in full", in each of PAY_0 and PAY_2 to PAY_6; this affects between
  2,759 accounts (PAY_0) and 4,895 accounts (PAY_6) per column, so the
  treatment is material to the delinquency characteristics and is recorded
  here rather than buried in code. There is no PAY_1 in the source data;
  the six repayment statuses are PAY_0 and PAY_2 to PAY_6.

### 3. Methodology

**Features.** The PD model uses 18 inputs. Fifteen numeric characteristics
enter the scorecard through WoE transformation: LIMIT_BAL, AGE, the six
repayment statuses PAY_0 and PAY_2 to PAY_6, and seven engineered features.
The engineered features are utilisation (most recent bill over limit),
avg_utilisation (six-month average bill over limit), pay_ratio (amount paid
over previous bill, clipped to the range -1 to 5), max_delinq (worst
months-past-due over six months), n_delinq (months with any delay),
n_severe (months delayed by 2 or more), and bill_trend (most recent bill
over the six-month average bill). The three categorical characteristics
SEX, EDUCATION and MARRIAGE enter as dummy variables. Their inclusion is a
known limitation for any production use and is challenged in the validation
report on fair-lending grounds.

**Champion PD model.** Logistic-regression scorecard on WoE-transformed
features. WoE bins are 10 quantile bins per characteristic, fitted on the
development sample only and applied unchanged to the hold-out, so binning
cannot leak hold-out information. Information values are reported in
outputs/woe_iv.csv; the strongest characteristics are PAY_0 (IV 0.878),
max_delinq (0.807), n_severe (0.696) and n_delinq (0.695), and the weakest
is AGE (0.019). Scorecard points use standard PDO scaling, 20 points to
double the odds, 600 points at odds of 1:50 (outputs/scorecard_points.csv).

**Challengers.** An XGBoost model on the raw features (300 trees, depth 4,
learning rate 0.05, subsample and column subsample 0.9) is trained for
benchmarking. The ML extension adds a GRU sequence model on the raw
six-month behavioural sequence and a monotonicity-constrained XGBoost with
SHAP importance and adverse-action reason codes. All challengers are
benchmarks, not production candidates, and are judged in section 7 of the
validation report.

**LGD and EAD.** EAD is drawn balance plus a credit conversion factor times
undrawn commitment, EAD = drawn + 0.50 × undrawn, with drawn floored at zero
and undrawn floored at zero. The 50% CCF is a documented assumption, flat
across accounts. LGD has no recovery data to estimate from in this dataset,
so it is a scenario parameter for unsecured revolving credit: 0.85 base
case, sensitivity range 0.70 to 0.95. Expected loss is PD × LGD × EAD at
account level, summed to the portfolio.

**Stress testing.** The stress module (src/05_cecl_stress.py) applies a
macro satellite overlay to account-level PDs. Scenario PDs shift through
the logit link as a function of the unemployment gap,
logit(PD_scenario) = logit(PD_base) + beta × (UR_scenario − UR_base), with
beta = 0.25 per percentage point of unemployment. Beta is an illustrative
assumption, not an estimated satellite model. The baseline unemployment
rate is the latest FRED UNRATE value at run time (4.1% in the recorded run);
adverse and severely adverse scenarios add 3.0 and 5.3 percentage points,
styled after the Federal Reserve's CCAR supervisory scenarios. One-period
PDs are converted to lifetime PD over an assumed two-year remaining life
with a 0.9 survival decay in the second year, a simplified CECL flavour,
and lifetime expected loss uses LGD 0.85 and CCF 0.50. The balance sheet is
static: no new originations, paydown dynamics or limit changes, and LGD
does not worsen across scenarios.

**Ongoing monitoring.** A simulated production batch is scored with the
frozen model each week and checked for population drift and calibration, as
documented in docs/Ongoing_Monitoring_Report.md.

### 4. Results

**PD discrimination** (outputs/pd_metrics.json):

| Model | Sample | AUC | Gini | KS |
|---|---|---|---|---|
| Logistic scorecard (champion) | Development | 0.770 | 0.540 | 0.418 |
| Logistic scorecard (champion) | Hold-out | 0.759 | 0.519 | 0.404 |
| XGBoost (challenger) | Development | 0.833 | 0.666 | 0.503 |
| XGBoost (challenger) | Hold-out | 0.780 | 0.561 | 0.425 |

The champion's development-to-hold-out AUC gap is about one point, so
overfitting is limited; the challenger gains about 2.1 AUC points on the
hold-out at the cost of a wider generalisation gap. A naive benchmark on
PAY_0 alone reaches AUC 0.682, so the full characteristic set adds about 7.7
points over the single strongest variable. Calibration and stability
results, including the mid-risk underprediction finding, are assessed in
the validation report: Brier score 0.142, PSI 0.002, largest decile
deviation 3.1 percentage points.

**Expected loss** on the hold-out portfolio at CCF 0.50
(outputs/el_summary.csv): portfolio EAD is NT$988.5M. Expected loss is
NT$124.6M at LGD 0.70 (12.6% of EAD), NT$151.3M at LGD 0.85 (15.3%), and
NT$169.1M at LGD 0.95 (17.1%). Because LGD and CCF are assumptions, these
figures should be read as a sensitivity range, not a point estimate.
Expected loss concentrates in low-limit segments: accounts with limits at
or below NT$50k have average PD 31.9% and observed default rate 31.0%,
against average PD 13.2% and observed 14.0% above NT$300k
(outputs/el_by_limit_band.csv). Average predicted PD tracks the observed
default rate closely within each limit band, which supports calibration
across that segmentation even though the PD-decile view shows the mid-band
deviation.

**Stress scenarios** (outputs/stress_scenarios.csv), recorded run:

| Scenario | Unemployment | Avg PD | Avg lifetime PD | EL / EAD |
|---|---|---|---|---|
| Baseline | 4.1% | 22.1% | 34.5% | 24.7% |
| Adverse | 7.1% | 34.0% | 50.2% | 37.6% |
| Severely adverse | 9.4% | 45.1% | 63.3% | 49.1% |

Average PD roughly doubles from baseline to severely adverse, which is the
order of magnitude seen in crisis experience for card portfolios, but the
level is driven by the assumed beta and must be quoted with that caveat.

### 5. Assumptions and limitations
- Single-period (next-month) default definition; the lifetime extension in
  the stress module, two-year remaining life with 0.9 decay, is a documented
  simplification, not an estimated term structure.
- LGD is assumed, not estimated (no workout or recovery data), and the CCF
  of 50% is flat across accounts with no segmentation.
- The macro overlay coefficient beta = 0.25 is illustrative until estimated
  from historical default and macro data in a satellite-model extension.
- No out-of-time sample exists. Development and hold-out are a random split
  of one 2005 snapshot, so performance through time and through a credit
  cycle is untested, and the portfolio is not representative of any current
  book.
- Demographic characteristics (SEX, EDUCATION, MARRIAGE, and AGE) are in the
  feature set. Production use would require fair-lending review and likely
  removal of protected-class variables.
- The delinquency characteristics are highly collinear by construction, so
  individual scorecard coefficients are not separately interpretable.
- Stress testing uses a single macro driver (unemployment), a static
  balance sheet, and scenario-invariant LGD. It is a miniature of the
  credit-loss block of a CCAR-style exercise, not a capital projection.

### 6. Implementation and reproducibility
Run `bash run_pipeline.sh` for the core pipeline (data preparation, PD
model, LGD/EAD, validation, stress). The ML extension runs separately with
`bash run_ml_extension.sh` after the core pipeline. All parameters are in
the script headers. Data are downloaded by src/00_download_data.py and are
not committed; metrics, tables and plots in outputs/ are committed as
evidence. GitHub Actions re-runs the pipeline on every push and fails the
build if champion hold-out AUC falls below 0.70, runs the ongoing
monitoring check weekly, and renders these documents to PDF on change.

# Ongoing Monitoring Report
## Retail Credit Card PD Model, SR 11-7 Ongoing Monitoring

SR 11-7 requires models to be monitored after deployment, not only validated
once. This report documents the monitoring design for the retail credit-card
PD model, the thresholds that trigger escalation, and a recorded drift
demonstration. The implementation is src/06_ongoing_monitoring.py, run
weekly by the ongoing-monitoring GitHub Actions workflow. Model development
is documented in docs/Model_Development_Document.md and independent
validation in docs/Independent_Validation_Report.md.

### 1. Design
There is no live production portfolio behind this project, so monitoring is
exercised on a simulated production batch. Each run draws a random 50%
sample of the 9,000-account hold-out portfolio, 4,500 accounts, and scores
it with the frozen development model. The model is never refitted inside the
monitoring job, which mirrors production: monitoring observes the deployed
model, it does not quietly improve it. An optional drift shock can be
injected with the --drift parameter, which swaps a chosen share of the batch
for accounts drawn from the highest-PD quintile of the hold-out portfolio,
simulating a deterioration in the mix of applicants or booked accounts. The
weekly workflow rotates seeds for natural batch variation and injects a
drifted batch (drift 0.35) one week in four, so the escalation path is
exercised regularly rather than only in theory.

### 2. Metrics and thresholds
Two checks run on every batch, and the report is written to
outputs/monitoring_report.json.

**Population stability index (PSI).** The distribution of predicted PDs in
the batch is compared with the development-sample PD distribution, using
development deciles as bin edges, PSI = Σ (actual share − expected share) ×
ln(actual share / expected share). Thresholds follow standard practice:
below 0.10 stable, 0.10 to 0.25 watch, above 0.25 breach. PSI is the leading
indicator in this design because it needs no outcomes; it can be computed
the moment a batch is scored, and it detects a shift in the population being
scored before that shift shows up in defaults.

**Calibration tracking.** The batch mean predicted PD is compared with the
observed default rate in the batch. This is the lagging indicator: in real
production, default outcomes take months to mature, so calibration evidence
arrives well after the scores that produced it. The two checks are
complementary by construction, one watching the input population, the other
watching realised accuracy.

### 3. Escalation
A PSI breach above 0.25 makes the monitoring script exit with a failure
code. In the weekly GitHub Actions workflow that failure opens an issue
automatically, which is the escalation a bank monitoring team would trigger:
a breached threshold creates a tracked item with an owner, rather than a
line in a report nobody reads. A watch-level result (0.10 to 0.25) is
recorded in the monitoring report without escalation, and repeated watch
results would be the signal to investigate population drift and consider
whether recalibration or redevelopment is due.

### 4. Recorded drift demonstration
The recorded demonstration run injected drift 0.35, replacing 35% of the
4,500-account batch with high-risk accounts:

| Item | Value |
|---|---|
| Batch size | 4,500 |
| Drift injected | 0.35 |
| PSI vs development | 0.3675 |
| Status | BREACH (above 0.25) |
| Predicted default rate | 33.6% |
| Observed default rate | 33.8% |

The monitor caught the injected shift: PSI rose to 0.3675, well past the
breach threshold, and the run escalated. Note the contrast between the two
indicators in this run. Calibration still tracked closely, predicted 33.6%
against observed 33.8%, because the swapped-in accounts were genuinely
riskier and the model scored them that way. PSI breached anyway, correctly:
the population being scored was no longer the population the model was
developed on, which is exactly the condition under which past validation
evidence stops being a reliable guide, even while short-run calibration
still looks fine. That separation, drift alarm first and accuracy evidence
later, is the reason both checks exist.

For reference, the development-versus-hold-out PSI at validation time was
0.002, far inside the stable band, as expected for a random split of one
snapshot.

### 5. Limitations
- The production batch is simulated by resampling the hold-out portfolio,
  and drift is injected artificially. No real time drift, seasonality, or
  policy change is observed, so this framework is exercised but not yet
  proven against a live book.
- Outcomes in the simulation are available immediately. In production the
  calibration check would lag scoring by the outcome window, which makes
  the PSI check more important, not less.
- Monitoring covers the score distribution and overall calibration only.
  It does not yet include characteristic-level stability (CSI), calibration
  by PD decile over time, discrimination tracking as outcomes mature, or
  override and manual-review rates. Decile-level calibration tracking is the
  first addition recommended, because finding F1 in the validation report
  already identifies the mid-risk band as the segment to watch.
- Thresholds are standard industry values, not calibrated to this
  portfolio's batch-to-batch variation. With real production batches they
  should be reviewed against observed PSI noise at the chosen batch size.

# FinLab | Two courses, one investigation

**Research charter** — How much can public statements tell us about future operating performance? Once we have a defensible forecast, does it add information beyond contemporaneous market valuations?

Start with the same blind prediction in both classrooms. Before opening the dashboard, write down whether you expect an estimated line to beat the identity line. Keep that prediction in your lab notebook. Revisit it after the capstone.

Each module fits a suggested 60-minute session with 15 minutes of instruction, 35 minutes of investigation and 10 minutes defending a conclusion. The opening lab works today. The tables describe the planned sequence and the artifacts students will build. Later modules require additional data and implementation.

## A • Machine learning through financial statements

For programmers comfortable with vectors, derivatives and Python. No accounting background assumed. By the end, students should be able to derive a baseline, implement a chronological experiment and defend a model choice on unfamiliar data.

| Week | Mini-lecture | Mini-lab and deliverable |
|---|---|---|
| 1 | Observation, label and availability date | Trace one forecast to two filings. Submit a timeline. |
| 2 | Sampling and missingness | Plot coverage by issuer and year. Explain why an absent fact differs from zero. |
| 3 | Scale and feature engineering | Compare dollar income with margin. Submit a unit-tested ratio function. |
| 4 | Least squares and persistence | Reproduce the opening result and plot residuals against prior margin. |
| 5 | Ridge and lasso | Add correlated predictors. Plot coefficient paths with scaling fitted inside each fold. |
| 6 | Logistic regression | Predict a margin fall of at least five points. Compare calibration with event frequency. |
| 7 | Trees and ensembles | Compare depth limits against a forest on identical dates. Report train and validation gaps. |
| 8 | Gradient boosting | Choose stopping time inside historical folds. Produce a learning curve. |
| 9 | PCA by SVD | Standardize ratios, inspect loadings and measure reconstruction error on later years. |
| 10 | Clustering | Cluster without sector labels. Quantify assignment stability after resampling issuers. |
| 11 | Anomaly detection | Rank outliers and audit three filings for extraction errors. |
| 12 | Neural networks | Compare a small MLP with ridge across random seeds. Show error dispersion. |
| 13 | Temporal dependence | Compare one lag with four on a common quarterly sample. Remove lags one at a time. |
| 14 | Prediction intervals | Calibrate on prior errors. Plot coverage and width by period. |
| 15 | Generalization | Compare future dates with unseen issuers. Document which question each split answers. |
| 16 | Capstone | Freeze a model and run once on untouched data. Deliver code, predictions and a model card. |

### Opening lab A • What exactly did we fit?

Write m = 100 × operating income / revenue. Let x be the last filed margin and y the following fiscal year's margin. Carry-forward predicts y = x. Pooled regression estimates y = a + bx by minimizing the sum of squared residuals. Centering gives b = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)² and a = ȳ − bx̄.

1. Open the audit table and select one forecast date d. Draw a vertical line at d. A training pair qualifies only if its **outcome** filing lies strictly to the left.
2. Reconstruct the pairs from annual.csv by matching adjacent periods within issuer. Check the count against Train N. Compute a and b for that date.
3. Score both methods by mean absolute error in percentage points. Repeat using squared error. Explain why fitting under one loss need not improve performance under another.
4. Submit a plot showing the identity line, fitted line and held-out point. Mark which observations were available at d.

**Instructor check** — Setting a = 0 and b = 1 recovers persistence. The fitted line cannot lose to that line on training squared error, yet it can lose on future absolute error. Ask students which of those two changes matters in their run.

## B • Investigating companies with data

For analysts, investors and business students comfortable with percentages. Start in the dashboard. Later sessions use guided worksheets or prepared model outputs. The final assessment is a research memo a skeptical colleague could audit.

| Week | Research question | Investigation and deliverable |
|---|---|---|
| 1 | What did we know on filing day? | Reconstruct one company snapshot and forecast from its annual report. |
| 2 | Can profitable companies run short of cash? | Reconcile operating income and cash flow. Write a two-metric health assessment. |
| 3 | Who counts as a peer? | Compare nearest neighbors before and after scaling. Defend a peer group. |
| 4 | Are we counting the same strength twice? | Interpret a correlation matrix and PCA loadings. Retire one redundant metric. |
| 5 | How should success be defined? | Compare growth and profitability rankings. Register one outcome before modeling. |
| 6 | How costly is a missed warning? | Set a deterioration threshold and price false alarms in a confusion matrix. |
| 7 | How persistent is profitability? | Compare the two forecasts. Write a recommendation about the forecasting method. |
| 8 | Does the path matter? | Match companies with similar current margins and opposing trends. Test added history. |
| 9 | Is an outlier economically meaningful? | Read the filing notes. Distinguish one-off charges from recurring changes. |
| 10 | What does the market reward? | Join dated prices and shares. Explain a fitted valuation multiple within a sector. |
| 11 | Why might valuation diverge? | Select a large residual and document two competing explanations. |
| 12 | Does divergence predict returns? | Compare prespecified groups against a benchmark including dividends and exits. |
| 13 | Would the conclusion survive a different decade? | Vary dates, sectors and costs. Report the weakest result. |
| 14 | Could someone check our prediction later? | Timestamp a paper portfolio, benchmark, evaluation date and rejection criterion. |

### Opening lab B • A filing arrives

Imagine you have to forecast how much operating income a company will earn per $100 of revenue next year. Apple's 2010 annual filing reports $18,385 million in operating income and $65,225 million in revenue. Dividing gives about $28.19 per $100. Carrying that forward is a concrete prediction.

1. Use annual.csv to find Apple's next annual observation. Compute the absolute miss. Check that both values use the same units.
2. Open FinLab.html. Keep 2018 as the first target year. Run all companies, then MSFT and META separately. Record the winning method and the size of its advantage.
3. Change the first year to 2022. Explain why choosing the most favorable window after seeing results would weaken a claim.
4. Write three sentences naming your preferred method, your strongest counterexample and the next piece of evidence you would seek.

**Instructor check** — Apple's 2011 margin was about 31.22%, a miss of roughly 3.03 points. In the 2018–2025 sample regression reduces Meta's error by about 0.44 points and increases Microsoft's by about 0.84. The filter changes whose predictions are scored. The fitted model still learns from all six companies.

## Shared research protocol

- **Pilot.** Six deliberately selected surviving companies, 89 annual records ending 2010–2025, uneven coverage. Each of 48 scored forecasts gets equal weight. The 2018–2025 results are now exploratory. Changing the start year changes scoring only.
- **Next experiment.** Add one predictor, the change in margin from the previous year. Compare persistence, one-feature and two-feature regression on identical eligible rows. Report the paired change in absolute error by firm and year. A small pilot cannot support confident population inference.
- **Expansion gate.** Before generalizing, reconstruct eligibility at each date including acquired and delisted firms. Track missing filings, amendments, units and tag transitions. Validate original values against archived filings. For quarterly data distinguish standalone periods from cumulative periods. Keep each data transformation within its training window.
- **Valuation gate.** Lock fundamentals-only forecasts before adding prices. Separately estimate log market capitalization from contemporaneous fundamentals. Define residual as observed minus predicted log capitalization. Test incremental forecast value against a price-aware benchmark. A residual can reflect omitted risks or growth expectations.
- **Prospective gate.** Freeze the universe, model, benchmark, costs and horizon before observing new outcomes. Use the first tradable session after disclosure. Include corporate actions and delisting proceeds. Account for correlated firms and overlapping horizons. Report inconclusive results explicitly.

### Assessment

Both tracks award 30 points for data provenance and timing, 25 for a fair baseline, 25 for reproducibility and 20 for interpretation and limitations. Any use of future information requires a corrected rerun. A negative finding can earn full credit.

Pair A4 with B7 for a joint review. The programmer explains which observations informed the model. The analyst challenges whether the chosen error measure answers the business question. Both sign off on a one-page experiment record listing the hypothesis, cutoff, eligible cases, model, baseline, score and strongest objection.

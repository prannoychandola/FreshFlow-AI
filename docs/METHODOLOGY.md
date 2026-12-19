# Methodology and limitations

## Forecast objective

The target is business-hour demand (06:00–21:59). A stockout flag of one marks a censored hour. Actual observed sales may be positive within flagged hours, so recovery never decreases any observed sale. On a clean day all business-hour sales are observable but still only a proxy for actual demand (e.g., lost substitutions cannot be observed).

## Profile method

For each store-product series, aggregate hourly observed sales from clean dates in the first 28 days. Shrink to a pooled global distribution with five pseudo-days. On a censored day estimate total demand as available-hour sales divided by the historical available-hour share when that share is at least 0.20. Otherwise use historical median total. Cap extrapolated scale at max(0.5, 3 × calibration-day 95th percentile); add only the positive difference between expected hourly sales and observed sales for censored hours. Profiles with no fully stocked calibration days fall back to pooled estimates. This simple approach will miss shocks and potentially systematic selection biases.

Initial-date profile recovery is retrospective. The training period begins after the profile date range, so no later test/validation data influences it.

## Forecast and evaluation

A histogram gradient boosting model with quantile loss estimates the median trained on historical observed sales; three identical-configuration models estimate 0.1, 0.5 and 0.9 quantiles using recovered-demand targets and lag history. Positive clipping and sorting avoid invalid quantile ordering. The comparison is with seven-day seasonal observed lag and seven-day observed rolling mean. No data from target date other than derived weekday is included.

Quantiles are learned on noisy proxy labels during stockouts. Their quality on the selected clean test rows does not establish performance on censored rows or new stores. We report raw point errors, bias, pinball losses, interval coverage and width. Calibration uses the finite-sample order statistic of nonnegative errors beyond the raw interval. This is empirical calibration, not an independent and identically distributed guarantee for autocorrelated data.

Artificial mask validation is an intentionally controlled stress test: on clean official eval days, zero a random contiguous block of 3–8 hours and mark as censored, then recover using profiles fitted entirely on the training calibration period. Real stockouts are nonrandom, so results cannot be extrapolated directly.

## Decision policy

Single-period newsvendor-style shortage/excess trade-off. Critical fractile is Cu/(Cu+Co); interpolation of estimated quantiles is an approximation rather than a complete demand distribution. Capacity caps total target stock; opening inventory cannot be discarded automatically. No actual purchase order is generated.

Replay is across independent clean historical days, not a continuous inventory trajectory. All policies face the same observable target and capacity. Excess inventory is treated as potential one-day expiry, not measured disposal. Stockout days are excluded because actual latent demand is unknown. Any real pilot needs opening stock, arriving orders, shelf life, lead times, cost weights, units and verified availability flags.

## Engineering verification

The actual source file fingerprints matched before training. The supplied tests cover recovery invariants, chronology, quantile crossing, calibration, optimizer constraints, artifact/metric consistency, API validations and saved-model inference. CI configuration is supplied but not remotely run by this release process. Docker configuration has not been executed. No paid AI API, credentials or customer data are required. The prototype is intended for localhost and has no authentication or multi-tenant security.

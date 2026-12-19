# Retailer data contract and shadow-validation workflow

A genuine pilot needs operator permission. FreshFlow's public benchmark data are anonymized normalized quantities, and the pretrained network may not transfer to real business units. The local pilot mode is a **shadow evaluator** only: it provides candidate forecasts and a baseline comparison without ordering anything.

## Hourly CSV schema

| Field | Meaning |
|---|---|
| series | Pseudonymous product-location key, for example BAKERY01_BREAD |
| date | YYYY-MM-DD in the retailer's consistent local calendar |
| hour | Integer hour beginning, exactly 6 through 21 inclusive |
| sales_qty | Actual recorded quantity sold in that hour, nonnegative |
| stockout | 1 if unavailable during the hour; 0 if fully available |
| unit | Stable short unit per series, e.g. loaf or kg |
| discount (optional) | Daily price multiplier, 1 normally; defaults to 1 |
| temperature_c (optional) | Daily temperature observation; defaults to 20 |
| rain_mm (optional) | Daily precipitation; defaults to 0 |

Every day must contain all 16 hourly rows; unknown hours must not be set to zero. Series must share an aligned consecutive date grid with at least 56 days. No customer names, addresses, phone numbers, payment details or identifiers are accepted. Optional context columns must be constant within each series/day. Use actual stock availability rather than deducing stockouts from zero sales.

## Workflow

1. With permission, collect product-level aggregated sales and availability data, keeping physical units consistent.
2. Run `python -m freshflow.pilot my_hourly_data.csv --validate-only`. Correct missing/duplicate hours, mixed units or malformed flags before forecasting.
3. Run `python -m freshflow.pilot my_hourly_data.csv --output my-pilot-results`.
4. The first 28 days fit one hourly profile per series. No pooled cross-unit quantities are used. Days 29–42 calibrate local interval margins when sufficient clean targets exist; unsupported horizons fall back to upstream margins and are marked unsupported. Days 43 onward form the chronological shadow period. The pretrained model is not tuned on these outcomes.
5. Review `pilot_report.json` and `pilot_forecasts.csv` locally. Each series is evaluated in its own unit. Report clean-target WAPE and bias, baseline WAPE and coverage. If clean outcomes are too sparse or underperform the baseline, collect more data and do not use the model for decisions.

The example `examples/pilot_normalized_sample.csv` is a 97-day, 1,552-row extract from store 0/product 129 of FreshRetailNet-50K development data (Dingdong Inc., CC BY 4.0; see DATASET.md). It is a format and integration smoke fixture; no live retailer or additional held-out effectiveness claim.

## Field validation before ordering

Collect opening physical stock, age/expiry dates, receipts, supplier minimums, lead times, verified waste and missed sales where observable. Confirm unit and cost assumptions with the operator. Start with shadow guidance reviewed by a person. A later controlled comparative pilot should report actual stock availability, measured expiry, total procurement and working-capital impacts with adequate time and uncertainty. Never treat latent demand estimates as directly observed missed sales. No customer data should be ingested or exported.

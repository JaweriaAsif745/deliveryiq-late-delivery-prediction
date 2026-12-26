# DeliveryIQ Model Card

> **Complete the measured-results section by running `python train.py`.** The script writes `artifacts/training_report.json`; copy the actual validation and sealed-test values below. Do not report guessed metrics.

## Intended use

DeliveryIQ is a prototype decision-support tool for estimating whether a QuickBite order may be late, at checkout. It is intended to help an operations team decide whether to proactively communicate with a customer or investigate capacity. It is not a delivery-time guarantee and must not automatically penalize a rider, restaurant, or customer.

## Prediction target and timing

- **Target (`y`):** `is_late` (1 = late, 0 = not late), as defined by the supplied fictional dataset.
- **Prediction moment:** immediately after checkout.
- **Safe inputs (`X`):** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`, plus the derived `estimated_total_mins = estimated_prep_mins + 2 × distance_km`.
- **Rejected columns:** `order_id` is an identifier; `actual_prep_mins` is only known after preparation; `delivery_mins` is observed after delivery and is direct future leakage. Neither outcome column is used as a feature.

The derived feature is a simple heuristic (two travel minutes per kilometre), not a measured ETA.

## Dataset

The supplied starter dataset contains 300 fictional QuickBite orders. It is small and may not represent real geography, weather, restaurants, drivers, traffic, or customer behavior. The training script uses a stratified 60/20/20 split with `random_state=42` (180 train, 60 validation, 60 sealed test rows, assuming the original 300-row file).

## Pipeline and model selection

Numeric columns use median imputation and standard scaling. Binary categorical inputs (`is_rainy`, `is_peak_hour`) use most-frequent imputation and one-hot encoding. These transformations are inside a `ColumnTransformer` and `Pipeline`, so their learned parameters are fitted only on training rows. Candidate models are compared on the same validation split against a `DummyClassifier`. The real model with the highest validation F1 at the fixed 0.35 cutoff is selected; it is refitted on train + validation and evaluated once on the sealed test set.

## Validation results and cutoff

Run `python train.py` and copy the output from `artifacts/training_report.json` here. The script reports precision, recall, F1, accuracy, and TN/FP/FN/TP for each validation candidate at cutoff **0.35**, plus the selected model's one-time sealed-test metrics. Do not substitute training scores for validation or test scores.

- Selected model: **populate from training_report.json**.
- Validation comparison: **populate from training_report.json**.
- Sealed-test confusion matrix and metrics: **populate from training_report.json**.
- Chosen cutoff: **0.35** (a prototype operating point, not a universally optimal threshold).

A false positive is an order flagged as late that is not late; it may cause unnecessary alerts or goodwill vouchers. A false negative is a late order not flagged; it may delay customer communication. The appropriate trade-off depends on the operational cost of each error and should be agreed with stakeholders before deployment.

## Error analysis

After training, inspect `validation_false_positive_examples` and `validation_false_negative_examples` in `artifacts/training_report.json`. Discuss at least one actual example of each type using its row index, actual label, predicted label, and probability. Do not invent case narratives from synthetic records.

## Fairness, limitations, and monitoring

The dataset is fictional, small, and has too few observations to support reliable subgroup fairness conclusions. No claims of fairness across neighborhoods, weather conditions, restaurants, or rider groups can be made from this dataset. Before any real deployment, collect representative data, check error rates and calibration across relevant operational groups, monitor performance and input drift (especially seasonal monsoon/rain patterns), document missingness, and retrain only through a reviewed process. Avoid using sensitive personal data or rider/customer identity as predictors.

## When NOT to use ML

Do not use this model to calculate a deterministic delivery fee such as `distance_km × PKR 50`; ordinary arithmetic is transparent, exact, and preferable to a learned prediction. Also do not use this prototype as the sole basis for rider discipline, compensation, refunds, or customer eligibility.

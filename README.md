# DeliveryIQ — Late Delivery Risk App (Track A)

A leakage-aware tabular classification project using the supplied fictional QuickBite dataset. It predicts `is_late` at checkout and provides single-order and batch CSV scoring through Streamlit.

## Project structure

```text
DeliveryIQ_TrackA/
├── app.py
├── pipeline.py
├── train.py
├── predict.py
├── MODEL_CARD.md
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── delivery_orders.csv   # copy from the starter repository
├── artifacts/               # generated locally; do not commit
└── tests/
    └── test_deliveryiq.py
```

## 1. Get the starter data

Copy `week3/day2/08_deliveryiq_starter/data/delivery_orders.csv` from the course repository into this project's `data/` directory. The supplied `new_orders.csv` can be used as an example batch input.

## 2. Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## 3. Train and evaluate

```bash
python train.py
```

This creates `artifacts/deliveryiq_v1.joblib` and `artifacts/training_report.json`. The data is split stratified into 60% train, 20% validation, and 20% sealed test using `random_state=42`, before any learned preprocessing is fitted. Candidate models share the same validation split and fixed 0.35 probability cutoff. The winner is chosen using validation F1, refitted on train + validation, and evaluated once on the sealed test set.

Review the generated report and complete the measured-results and error-analysis sections in `MODEL_CARD.md`.

## 4. Run inference and tests

```bash
python predict.py
python -m pytest -q
```

## 5. Launch Streamlit

```bash
streamlit run app.py
```

The app supports an interactive single-order form, adjustable warning cutoff, batch CSV upload, rejected-row reporting, and downloadable scored CSV output. Batch input requires `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, and `is_peak_hour`.

## Problem framing and leakage check

- Target: `is_late`.
- Checkout-safe inputs: distance, item count, estimated preparation time, rain flag, peak-hour flag, and a deterministic estimated-total-minutes feature.
- Rejected: `order_id` (identifier), `actual_prep_mins` (post-checkout), and `delivery_mins` (post-delivery outcome / future leakage).

All learned imputation, scaling, and one-hot encoding live inside a scikit-learn `ColumnTransformer` and `Pipeline`. Input constraints are checked with Pydantic before inference.

## Reproducibility and responsible use

Random seeds are fixed at 42. This is a small fictional teaching dataset, not a production-ready service. See [MODEL_CARD.md](MODEL_CARD.md) for intended use, limitations, fairness considerations, drift monitoring, and cases where ML should not be used.

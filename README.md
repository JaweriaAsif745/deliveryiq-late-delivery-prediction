# DeliveryIQ – Late Delivery Prediction

**A Machine Learning Web Application for Predicting Late Deliveries**

## Overview

DeliveryIQ is a machine learning-based web application that predicts whether a delivery is likely to be late. It uses delivery-related information, including distance, item count, estimated preparation time, weather conditions, and peak-hour status, to generate predictions.

The project combines a complete machine learning workflow with an interactive web interface developed using Streamlit. Users can enter delivery information individually or upload a CSV file to generate predictions for multiple deliveries.

## Application Preview

DeliveryIQ provides a simple and interactive interface where users can enter delivery details and receive machine learning predictions.

### Main Application

![DeliveryIQ Streamlit Application](screenshots/home.png)

### Single Delivery Prediction

Users can enter the required delivery information and check whether a delivery is predicted to be late.

![Single Prediction](screenshots/single_prediction.png)

### Batch Prediction

Users can upload a CSV file containing multiple delivery records and obtain predictions for all valid entries.

![Batch Prediction](screenshots/batch_prediction.png)

## Key Features

- Interactive Streamlit web application.
- Single-delivery prediction through user input.
- Batch prediction through CSV file upload.
- Feature engineering for estimated total delivery time.
- Missing-value handling.
- Numerical feature scaling.
- Categorical feature encoding.
- Comparison of a Dummy Classifier baseline with machine learning models.
- Model evaluation using classification metrics.
- Saved and reusable machine learning pipeline.
- Input validation before prediction.

## Problem Statement

Late deliveries can negatively affect customer satisfaction and delivery operations. Predicting potential delays can help delivery businesses identify orders that may require attention.

The objective of DeliveryIQ is to build a binary classification system that predicts whether a delivery will be late using available delivery-related features.

## Input Features

| Feature | Description |
|---|---|
| distance_km | Delivery distance in kilometers |
| item_count | Number of items in the order |
| estimated_prep_mins | Estimated preparation time |
| is_rainy | Indicates whether it is raining |
| is_peak_hour | Indicates whether the order occurs during peak hours |
| estimated_total_mins | Engineered estimated total time |

**Target Variable:** `is_late`

The target indicates whether a delivery is late.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Pytest

## Machine Learning Workflow

1. Load and inspect the delivery dataset.
2. Perform feature engineering.
3. Separate input features and target variable.
4. Split the data into training, validation, and test sets.
5. Build preprocessing pipelines for numerical and categorical features.
6. Train a baseline classifier and machine learning models.
7. Compare model performance.
8. Evaluate the selected model using classification metrics.
9. Save the trained pipeline for future predictions.
10. Integrate the model into the Streamlit application.

## Project Structure

```text
DeliveryIQ/
│
├── app.py
├── train.py
├── predict.py
├── pipeline.py
├── requirements.txt
├── README.md
├── MODEL_CARD.md
├── .gitignore
│
├── screenshots/
│   ├── home.png
│   ├── CSV_upload.png
│   └── about.png
│
├── data/
├── tests/
└── artifacts/
```

The `artifacts/` directory contains generated model and evaluation files and is created locally during training.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/deliveryiq-late-delivery-prediction.git
```

### 2. Navigate to the project directory

```bash
cd deliveryiq-late-delivery-prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python 3.12 is recommended.

## Dataset

Place the provided dataset inside the `data/` directory using the filename expected by the training script.

The dataset should contain the required delivery input features and the target column `is_late`.

The dataset is not included in this repository unless redistribution is permitted.

## Train the Model

Run:

```bash
python train.py
```

This command performs model training, comparison, and evaluation. The trained pipeline and evaluation outputs are saved locally.

## Run the Streamlit Application

After successfully training the model, run:

```bash
python -m streamlit run app.py
```

The application will open in your browser.

Users can choose between single-delivery prediction and batch CSV prediction.

## Model Evaluation

The classification models are evaluated using:

- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1-score
- Decision threshold

A Dummy Classifier is included as a baseline for model comparison.

Actual evaluation results and the selected model should be documented after training.

## Limitations

- Prediction quality depends on the quality and representativeness of the dataset.
- Unexpected traffic and operational conditions may influence delivery outcomes.
- Predictions are estimates and do not guarantee actual delivery times.
- Model performance may vary when applied to different delivery environments.
- The system is intended for educational and demonstration purposes, not as a production decision-making system.

## Intended Use

DeliveryIQ is an academic machine learning project demonstrating data preprocessing, feature engineering, classification, model evaluation, and deployment through an interactive Streamlit application.

## Author

**Jaweria Asif**

Machine Learning Project – DeliveryIQ

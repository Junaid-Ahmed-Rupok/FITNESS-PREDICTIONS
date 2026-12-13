# Smartwatch Rating Prediction

Predicts a smartwatch's user rating from its device specifications, and serves the best model through a Streamlit app.

## Overview

- **Task:** Regression on the `Rating` column of a smartwatch specification dataset (`fitness_data.csv`).
- **Cleaning:** Cleans the weight field (strips units, averages ranges), fills missing values (mean for numbers, mode for text), drops duplicates and ordinal-encodes categorical columns.
- **Models compared:** XGBoost, AdaBoost, Linear Regression, Ridge, Lasso and Random Forest regressors, each on its own top-ranked features.
- **Model selection:** The model with the lowest 5-fold cross-validated RMSE (root mean squared error) is saved as `model.pkl`; R², MAE (mean absolute error) and MSE (mean squared error) are printed for each model.

## Repository layout

| File | Purpose |
|------|---------|
| `cleaning.py` | Loads the raw CSV, cleans and encodes it, and saves the cleaned dataframe and `encoder.pkl`. |
| `training.py` | Splits the data, compares the models and saves the best one with its feature list. |
| `new_predictions.py` | Builds the encoder used at prediction time (`modified_encoder.pkl`) and predicts from a desktop prompt (easygui). |
| `app.py` | Streamlit web app for single predictions. |
| `*.pkl` | Saved model, features and encoders, so the app runs without retraining. |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain, set the dataset path at the bottom of `cleaning.py`, then run:

```bash
python cleaning.py
python training.py
python new_predictions.py   # rebuilds modified_encoder.pkl for the app
```

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Streamlit, joblib.

## Author

Sarder Junaid Ahmed ([@Junaid-Ahmed-Rupok](https://github.com/Junaid-Ahmed-Rupok))

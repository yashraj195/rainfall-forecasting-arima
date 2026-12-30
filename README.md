# Rainfall Forecasting using ARIMA (Time Series)

A time-series project that forecasts the **daily precipitation in Houston** with ARIMA models from `statsmodels`, after checking the series for stationarity and looking at its autocorrelation.

> **Main finding:** all three ARIMA models give almost the same forecast, a flat line at the average rainfall (0.389). The AR and MA terms are not statistically significant, so past rainfall does not help predict future rainfall in this dataset. The series also shows no seasonal pattern, so seasonal models such as SARIMA were not used.

## Overview

The notebook loads a 2-year weather dataset for 20 US cities, picks Houston, turns the five readings per day into one daily average, tests stationarity (ADF and KPSS), reads the ACF and PACF plots, trains three ARIMA models on the first 80% of the days and forecasts the remaining 20%.

## Dataset

- **File:** `usa_rain_prediction_dataset_2024_2025.csv` (73,100 rows, 9 columns, no missing values, no duplicates)
- **Source:** Kaggle "USA rain prediction" dataset for 2024 to 2025 (see [data/README.md](data/README.md)).
- **Coverage:** 20 US cities, 731 days (2024-01-01 to 2025-12-31). Every city has **5 records per date**.

| Column | Description |
|---|---|
| Date | Day of the record |
| Location | One of 20 US cities (Houston, New York, Denver, ...) |
| Temperature, Humidity, Wind Speed, Cloud Cover, Pressure | Weather measurements |
| **Precipitation** | **Series forecast in this project** |
| Rain Tomorrow | 0 / 1 flag (22% of rows are 1); not used here |

The weather values look uniformly distributed over fixed ranges (for example humidity 20 to 100 and pressure 970 to 1,040, with standard deviations that match uniform random values), which suggests the data is synthetic.

## Workflow

1. **Load and clean:** parse the dates, sort by date, check for nulls and duplicates.
2. **Select Houston:** 3,655 rows (5 per day).
3. **Aggregate to daily:** `resample("D").mean()` on `Precipitation`, giving 731 daily values with no gaps.
4. **Stationarity tests:** ADF test (p-value 0.0) and KPSS test (p-value 0.1). Both agree that the series is stationary, so no differencing is needed (`d = 0`).
5. **ACF and PACF plots** (40 and 20 lags) to choose the AR and MA orders.
6. **Chronological 80/20 split:** 584 training days (2024-01-01 to 2025-08-06) and 147 test days (2025-08-07 to 2025-12-31).
7. **Train three models** on the training days: `ARIMA(0,0,0)`, `ARIMA(1,0,0)` and `ARIMA(0,0,1)`.
8. **Forecast** all 147 test days and compare MAE and RMSE.
9. **Plot the forecast** against the actual test values, then again with a 95% prediction interval (`get_forecast`), and plot Houston's monthly average precipitation.
10. **Save** the ARIMA(0,0,0) model with `arima_model.save('arima.pkl')`.

## Results

| Model | AR / MA coefficient (p-value) | AIC | BIC | MAE | RMSE |
|---|---|---|---|---|---|
| ARIMA(0,0,0) (constant only) | none | **-137.84** | **-129.10** | 0.16527 | 0.19713 |
| ARIMA(1,0,0) | AR(1) = 0.040 (p = 0.36) | -136.76 | -123.65 | 0.16517 | 0.19707 |
| ARIMA(0,0,1) | MA(1) = 0.040 (p = 0.35) | -136.78 | -123.67 | 0.16518 | 0.19708 |

- **The three models are practically identical.** The differences in MAE are about 0.0001.
- **The AR(1) and MA(1) terms are not significant** (p-values 0.36 and 0.35), and the simplest model has the best AIC and BIC. Day-to-day rainfall behaves like random noise around its mean.
- **The forecasts are flat.** ARIMA(0,0,0) predicts the constant 0.3889 for every test day. The AR and MA models start slightly higher (about 0.403) and settle on the same 0.389 after one or two days.
- **An error of about 0.165** on a series whose average is 0.389 is large, but a flat-line forecast is the best any of these models can do on this data.
- **Prediction interval:** 98.6% of the 147 test days fall inside the 95% interval of the ARIMA(0,0,0) forecast. The band is wide (the lower bound is clipped at 0, because rainfall cannot be negative), which fits a model that predicts the average with no day-to-day signal.
- **No seasonality:** the series shows no seasonal pattern, so a seasonal model (SARIMA) was not pursued; ARIMA with `d = 0` is enough for this data.

## Tech Stack

Python 3 · pandas · NumPy · statsmodels · scikit-learn · Matplotlib · Jupyter / Google Colab

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/yashraj195/rainfall-forecasting-arima.git
cd rainfall-forecasting-arima

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset to data/usa_rain_prediction_dataset_2024_2025.csv

# 5. Launch the notebook
jupyter notebook notebooks/Rainfall_forecast_ts.ipynb
```

> **Note:** The notebook was written in Google Colab and reads the CSV from a Google Drive path
> (`/content/drive/MyDrive/archive (6)/`). To run it locally, change the path to
> `../data/usa_rain_prediction_dataset_2024_2025.csv` and remove the `%cd` cell.

## Project Structure

```
rainfall-forecasting-arima/
├── notebooks/
│   └── Rainfall_forecast_ts.ipynb
├── data/
│   └── README.md          # where to get the CSV file
├── requirements.txt
├── .gitignore
└── README.md
```

## Possible Improvements

- **Check the residuals:** plot them and their ACF to confirm that nothing predictable is left over.
- **Search the ARIMA orders systematically** (a small grid over p and q using AIC, or `pmdarima.auto_arima`) instead of trying three by hand.
- **Try a dataset with real structure.** This data looks synthetic and has no usable pattern in rainfall. A real daily or monthly precipitation record (for example from NOAA) usually has seasonality, which is where SARIMA would be worth using. Monthly averages may also be easier to forecast than noisy daily values.
- **Use the other variables** (humidity, cloud cover, pressure) as extra inputs in a model with exogenous variables, or turn the `Rain Tomorrow` column into a classification task, after first checking whether they correlate with rainfall at all.
- **Tidy the notebook:** `SARIMAX` is imported but not used, and the repeated `df_hs.head()` and `describe()` cells can be removed.

## Author

**Yash Raj**: [GitHub](https://github.com/yashraj195)

# Finance & Economics Forecasting Dashboard

An interactive Streamlit dashboard for our bootcamp project on the
[Finance & Economics Dataset](https://www.kaggle.com/datasets/khushikyad001/finance-and-economics-dataset-2000-present) (2000–2008).
It lets you explore economic indicators, run monthly forecasting models and compare them with a simple baseline.
The daily data is averaged into months; each model uses the past 6 months to predict the next.

**Team:** Malaya Wilburd, John Boyle, Daniel Ekong, Maggie Wolf

## Features
All charts are interactive (hover for values, drag to zoom, double-click to reset).
- **Filters:** indicator (unemployment, inflation, GDP growth, interest rate, stock index close), date range,
  which models to show, forecast horizon (1, 3 or 6 months ahead)
- **Explore:** daily values with the monthly average, summary stats, month-to-month autocorrelation, correlation heatmap
- **Forecast:** actual vs. predicted for every selected model on the test months, a 95% interval for any model,
  MAE / RMSE / MAPE vs. the baseline, training curves
- **Model comparison:** all four models ranked by MAE, RMSE or MAPE, plus a train vs. test error check
- **Conclusions:** key findings and future directions

## Models
All four use the same setup: daily data averaged into months, the past 6 months as input, a 70% / 10% / 20%
train / validation / test split in time order.
| Model | What it is |
|---|---|
| Mean baseline | Always predicts the training average |
| Perceptron | A single neuron (one weight per past month + bias) |
| Neural Network | Two hidden layers (16 and 8 neurons, ReLU) |
| LSTM | 16 LSTM units reading the 6 months in order (same recipe as the LSTM notebook) |

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
Keep `finance_economics_dataset.csv` in the same folder as `app.py`. The app opens at http://localhost:8501.
All models train the first time you open the Forecast tab (about 20 seconds), then the results are cached.

## Files
| File | What it is |
|---|---|
| `app.py` | The Streamlit dashboard |
| `finance_economics_dataset.csv` | The dataset |
| `requirements.txt` | Python packages needed |

## Key finding
No model (perceptron, neural network or LSTM) beats simply predicting the training average for next month's
unemployment (baseline MAE 0.545 vs. LSTM 0.582, perceptron 0.657, neural network 0.664). The dataset has no month-to-month
persistence and no correlation between indicators, which points to synthetic data. Future work: rerun the same
pipeline on real data from FRED and Yahoo Finance.

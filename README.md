# Finance & Economics Forecasting Dashboard

An interactive Streamlit dashboard for our bootcamp project on the
[Finance & Economics Dataset](https://www.kaggle.com/datasets/khushikyad001/finance-and-economics-dataset-2000-present) (2000–2008).
It lets you explore economic indicators, run forecasting models and compare them with a simple baseline.

**Team:** Malaya Wilburd, John Boyle, Daniel Ekong, Maggie Wolf

## Features
- **Filters:** indicator (unemployment, inflation, GDP growth, interest rate, stock index close), date range, model, forecast horizon (1, 7 or 30 steps)
- **Explore:** time series with a rolling average, summary stats, correlation heatmap
- **Forecast:** actual vs. predicted with a 95% interval, MAE / RMSE / MAPE vs. the baseline, training curves
- **Model comparison:** mean baseline, perceptron and neural network ranked by error, plus the LSTM results from our LSTM notebook
- **Conclusions:** key findings and future directions

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
Keep `finance_economics_dataset.csv` in the same folder as `app.py`. The app opens at http://localhost:8501.
The models train the first time you open the Forecast tab (about 30 seconds), then the results are cached.

## Files
| File | What it is |
|---|---|
| `app.py` | The Streamlit dashboard |
| `finance_economics_dataset.csv` | The dataset |
| `requirements.txt` | Python packages needed |

## Key finding
No model (perceptron, neural network or LSTM) beats simply predicting the mean. The dataset has no day-to-day
persistence and no correlation between indicators, which points to synthetic data. Future work: rerun the same
pipeline on real data from FRED and Yahoo Finance.

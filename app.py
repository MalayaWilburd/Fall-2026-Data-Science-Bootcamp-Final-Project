# Finance & Economics Forecasting Dashboard
# Run with:  streamlit run app.py   (keep finance_economics_dataset.csv in the same folder)
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

st.set_page_config(page_title="Finance & Economics Forecasting", layout="wide")

# LSTM results from the LSTM notebook (unemployment rate, 1 day ahead, 70/10/20 split)
LSTM_RESULTS = pd.DataFrame({"MAE": [3.187, 3.190], "RMSE": [3.716, 3.712], "MAPE (%)": [57.47, 55.16]},
                            index=["Mean baseline", "LSTM"])

MACRO = ["Unemployment Rate (%)", "Inflation Rate (%)", "GDP Growth (%)", "Interest Rate (%)"]
INDICES = ["S&P 500", "NASDAQ", "Dow Jones"]
WINDOW = 10


@st.cache_data
def load_data():
    return pd.read_csv("finance_economics_dataset.csv", parse_dates=["Date"]).sort_values("Date")


def get_series(df, indicator):
    if indicator in MACRO:
        return df.set_index("Date")[indicator]
    index_name = indicator.replace(" close", "")
    return df[df["Stock Index"] == index_name].set_index("Date")["Close Price"]


def scores(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAPE (%)": 100 * mean_absolute_percentage_error(y, p)}


@st.cache_resource(show_spinner="Training models (a few seconds)...")
def train_models(indicator, horizon):
    import tensorflow as tf
    from tensorflow import keras
    keras.utils.set_random_seed(42)

    series = get_series(load_data(), indicator)
    data = pd.DataFrame({f"lag{k}": series.shift(k - 1) for k in range(WINDOW, 0, -1)})  # last 10 values
    data["target"] = series.shift(-horizon)  # value `horizon` steps ahead
    data = data.dropna()

    n = len(data)
    i_val, i_test = int(n * 0.7), int(n * 0.8)
    train, val, test = data.iloc[:i_val], data.iloc[i_val:i_test], data.iloc[i_test:]
    feats = [c for c in data.columns if c.startswith("lag")]
    xs, ys = StandardScaler().fit(train[feats]), StandardScaler().fit(train[["target"]])
    X = {k: xs.transform(v[feats]) for k, v in [("tr", train), ("va", val), ("te", test)]}
    y_tr, y_va = ys.transform(train[["target"]]).ravel(), ys.transform(val[["target"]]).ravel()

    def build(hidden):
        m = keras.Sequential([keras.layers.Input(shape=(WINDOW,))] +
                             [keras.layers.Dense(h, activation="relu") for h in hidden] + [keras.layers.Dense(1)])
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        return m

    out = {"dates": test.index, "actual": test["target"].values, "preds": {}, "band": {}, "history": {}}
    mean_pred = np.full(len(test), train["target"].mean())
    out["preds"]["Mean baseline"] = mean_pred
    out["band"]["Mean baseline"] = 1.96 * train["target"].std()
    for name, hidden in [("Perceptron", []), ("Neural Network", [16, 8])]:
        m = build(hidden)
        h = m.fit(X["tr"], y_tr, validation_data=(X["va"], y_va), epochs=50, batch_size=32, verbose=0)
        out["preds"][name] = ys.inverse_transform(m.predict(X["te"], verbose=0)).ravel()
        train_pred = ys.inverse_transform(m.predict(X["tr"], verbose=0)).ravel()
        out["band"][name] = 1.96 * np.std(train["target"].values - train_pred)
        out["history"][name] = h.history
    out["scores"] = {k: scores(out["actual"], p) for k, p in out["preds"].items()}
    return out


df = load_data()

# ---------------- Sidebar filters ----------------
st.sidebar.title("Filters")
indicator = st.sidebar.selectbox("Indicator", MACRO + [f"{i} close" for i in INDICES])
dmin, dmax = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.slider("Date range (zoom)", min_value=dmin, max_value=dmax, value=(dmin, dmax),
                               format="MMM YYYY")
model_name = st.sidebar.selectbox("Model", ["Perceptron", "Neural Network", "LSTM", "Mean baseline"])
horizon = st.sidebar.radio("Forecast horizon (steps ahead)", [1, 7, 30], horizontal=True)
st.sidebar.caption("Split: 70% train / 10% validation / 20% test, in time order. Input: last 10 values.")

st.title("Finance & Economics Forecasting Dashboard")
st.caption("Explore the indicators, test forecasting models and compare them against a simple baseline.")

series = get_series(df, indicator)
start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
window = series.loc[start:end]

tab1, tab2, tab3, tab4 = st.tabs(["1. Explore", "2. Forecast", "3. Model comparison", "4. Conclusions"])

# ---------------- Tab 1: Explore ----------------
with tab1:
    st.subheader(f"{indicator}: {date_range[0]:%b %Y} to {date_range[1]:%b %Y}")
    roll = st.slider("Rolling average window (days)", 7, 90, 30)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(window.index, window.values, lw=0.7, alpha=0.5, label="daily")
    ax.plot(window.index, window.rolling(roll).mean(), lw=2, label=f"{roll}-day rolling average")
    ax.legend(loc="upper left");
    ax.set_ylabel(indicator)
    st.pyplot(fig)

    c1, c2, c3 = st.columns(3)
    c1.metric("Average", f"{window.mean():,.2f}")
    c2.metric("Std deviation", f"{window.std():,.2f}")
    c3.metric("Day-to-day autocorrelation", f"{window.autocorr(1):.2f}",
              help="How similar each value is to the previous one. Real economic data would be close to 1.")

    st.subheader("Correlation between key variables")
    key = df.set_index("Date").loc[start:end, ["Close Price"] + MACRO]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(key.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    c1, c2 = st.columns([3, 2])
    c1.pyplot(fig)
    c2.info("All correlations are close to 0: the indicators move independently of each other, "
            "and each one has almost no memory of its previous value.")

# ---------------- Tab 2: Forecast ----------------
with tab2:
    if model_name == "LSTM":
        st.subheader("LSTM: predicting Unemployment Rate (%) 1 day ahead (from the LSTM notebook)")
        l, b = LSTM_RESULTS.loc["LSTM"], LSTM_RESULTS.loc["Mean baseline"]
        c1, c2, c3 = st.columns(3)
        for col, m in zip([c1, c2, c3], ["MAE", "RMSE", "MAPE (%)"]):
            col.metric(m, f"{l[m]:.3f}", delta=f"{l[m] - b[m]:+.3f} vs baseline", delta_color="inverse")
        st.dataframe(LSTM_RESULTS.style.format("{:.3f}").highlight_min(axis=0, color="#c6efce"))
        st.info("The LSTM's loss converged to the variance of the data, the same error as always predicting the mean. "
                "It found no pattern over time, consistent with our EDA finding of no day-to-day persistence. "
                "These results come from the LSTM notebook, so the indicator and horizon filters don't apply here.")
    else:
        res = train_models(indicator, horizon)
        st.subheader(f"{model_name}: predicting {indicator} {horizon} step(s) ahead (test period)")
        s, b = res["scores"][model_name], res["scores"]["Mean baseline"]
        c1, c2, c3 = st.columns(3)
        for col, m in zip([c1, c2, c3], ["MAE", "RMSE", "MAPE (%)"]):
            col.metric(m, f"{s[m]:.3f}", delta=f"{s[m] - b[m]:+.3f} vs baseline", delta_color="inverse")

        show_last = st.slider("Show the last N test points", 30, len(res["dates"]), 100)
        sl = slice(-show_last, None)
        d, actual, pred = res["dates"][sl], res["actual"][sl], res["preds"][model_name][sl]
        band = res["band"][model_name]
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(d, actual, color="black", lw=1, label="Actual")
        ax.plot(d, pred, color="C0", lw=2, label=model_name)
        ax.fill_between(d, pred - band, pred + band, color="C0", alpha=0.15, label="95% interval")
        if model_name != "Mean baseline":
            ax.plot(d, res["preds"]["Mean baseline"][sl], "--", color="C1", label="Mean baseline")
        ax.legend(loc="lower right");
        ax.set_ylabel(indicator)
        st.pyplot(fig)

        if model_name in res["history"]:
            with st.expander("Training curve"):
                h = res["history"][model_name]
                fig, ax = plt.subplots(figsize=(7, 3))
                ax.plot(h["loss"], label="train loss");
                ax.plot(h["val_loss"], label="validation loss")
                ax.set_xlabel("Epoch");
                ax.set_ylabel("MSE (scaled)");
                ax.legend()
                st.pyplot(fig)

# ---------------- Tab 3: Model comparison ----------------
with tab3:
    res = train_models(indicator, horizon)
    table = pd.DataFrame(res["scores"]).T
    table = table.sort_values("MAE").round(3)
    st.subheader(f"All models: {indicator}, {horizon} step(s) ahead")
    st.dataframe(table.style.format("{:.3f}").highlight_min(axis=0, color="#c6efce"))

    fig, ax = plt.subplots(figsize=(8, 3.2))
    colors = ["#2ca02c" if i == 0 else "#9e9e9e" for i in range(len(table))]
    bars = ax.barh(table.index[::-1], table["MAE"][::-1], color=colors[::-1])
    ax.bar_label(bars, fmt="%.3f", padding=3);
    ax.set_xlim(0, table["MAE"].max() * 1.15)
    ax.set_xlabel("MAE (lower is better)")
    st.pyplot(fig)

    st.subheader("LSTM results (from the LSTM notebook: unemployment rate, 1 day ahead)")
    st.dataframe(LSTM_RESULTS.style.format("{:.3f}").highlight_min(axis=0, color="#c6efce"))
    st.caption("The LSTM's MAE is 0.003 above its mean baseline: no improvement. Its slightly lower MAPE comes from "
               "predicting a bit below the mean, not from finding a pattern.")

    best = table.index[0]
    gap = (table["MAE"].max() - table["MAE"].min()) / table["MAE"].min() * 100
    st.success(f"Best model: **{best}**. All models are within {gap:.1f}% of each other on MAE.")

# ---------------- Tab 4: Conclusions ----------------
with tab4:
    st.subheader("Key takeaways")
    st.markdown("""
- **No model beats the mean baseline.** From a single neuron to an LSTM, every model ends up predicting
  close to the average.
- **More complexity doesn't help.** The data has no pattern over time (autocorrelation ≈ 0), so there is
  nothing for a model to learn.
- **This confirms our EDA:** the dataset is synthetic. Values jump unrealistically from day to day and the
  indicators aren't related to each other.

**Future direction:** run the same pipeline on real data (S&P 500 prices and FRED macro indicators such as
unemployment, CPI and the Fed funds rate). Real data changes slowly and has real relationships, so the models
would have patterns to learn.
""")

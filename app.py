# Finance & Economics Forecasting Dashboard (monthly)
# Run with:  streamlit run app.py   (keep finance_economics_dataset.csv in the same folder)
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Finance & Economics Forecasting", layout="wide")

MACRO = ["Unemployment Rate (%)", "Inflation Rate (%)", "GDP Growth (%)", "Interest Rate (%)"]
INDICES = ["S&P 500", "NASDAQ", "Dow Jones"]
MODELS = ["Mean baseline", "Perceptron", "Neural Network", "LSTM"]
COLORS = {"Actual": "#222222", "Mean baseline": "#ff7f0e", "Perceptron": "#1f77b4",
          "Neural Network": "#2ca02c", "LSTM": "#9467bd"}
MODEL_INFO = {
    "Mean baseline": "Always predicts the training average. Any useful model has to beat this.",
    "Perceptron": "A single neuron: one weight per past month plus a bias. The simplest neural network.",
    "Neural Network": "Two hidden layers (16 and 8 neurons, ReLU). A bigger version of the perceptron.",
    "LSTM": "A recurrent network (16 LSTM units) that reads the past 6 months in order, built for sequences.",
}
LOOKBACK = 6                   # past months each model sees (same as the LSTM notebook)
TRAIN_END, VAL_END = 0.7, 0.8  # 70% train / 10% validation / 20% test


# ---------------------------------------------------------------- data + models
@st.cache_data
def load_data():
    return pd.read_csv("finance_economics_dataset.csv", parse_dates=["Date"]).sort_values("Date")


def get_daily(df, indicator):
    if indicator in MACRO:
        return df.set_index("Date")[indicator]
    return df[df["Stock Index"] == indicator.replace(" close", "")].set_index("Date")["Close Price"]


def get_monthly(df, indicator):
    return get_daily(df, indicator).resample("ME").mean().dropna()


def score(actual, pred):
    err = actual - pred
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE (%)": float(np.mean(np.abs(err / actual)) * 100)}


@st.cache_resource(show_spinner="Training perceptron, neural network and LSTM (about 20 seconds the first time)...")
def train_models(indicator, horizon):
    from tensorflow import keras

    monthly = get_monthly(load_data(), indicator)
    series, dates = monthly.values.astype(float), monthly.index
    n = len(series)
    train_end, val_end = int(n * TRAIN_END), int(n * VAL_END)

    scaler = MinMaxScaler().fit(series[:train_end].reshape(-1, 1))       # fit on training months only
    scaled = scaler.transform(series.reshape(-1, 1)).flatten()

    def make_windows(start, end):
        # target = month t; input = the 6 months ending `horizon` months before t
        X, y = [], []
        for t in range(max(start, LOOKBACK + horizon - 1), end):
            X.append(scaled[t - horizon - LOOKBACK + 1: t - horizon + 1]); y.append(scaled[t])
        return np.array(X), np.array(y)

    X_tr, y_tr = make_windows(0, train_end)
    X_va, y_va = make_windows(train_end, val_end)
    X_te, _ = make_windows(val_end, n)
    actual = series[val_end:]
    y_tr_real = scaler.inverse_transform(y_tr.reshape(-1, 1)).flatten()
    early_stop = lambda: keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    out = {"dates": dates[val_end:], "actual": actual, "train_end_date": dates[train_end],
           "val_end_date": dates[val_end], "preds": {}, "band": {}, "history": {}, "train_scores": {}}
    mean = series[:train_end].mean()
    out["preds"]["Mean baseline"] = np.full(len(actual), mean)
    out["band"]["Mean baseline"] = 1.96 * series[:train_end].std()
    out["train_scores"]["Mean baseline"] = score(y_tr_real, np.full(len(y_tr_real), mean))

    def fit(name, model, Xtr, Xva, Xte):
        h = model.fit(Xtr, y_tr, validation_data=(Xva, y_va), epochs=200, batch_size=8, verbose=0,
                      callbacks=[early_stop()])
        inv = lambda X: scaler.inverse_transform(model.predict(X, verbose=0)).flatten()
        train_pred = inv(Xtr)
        out["preds"][name] = inv(Xte)
        out["band"][name] = 1.96 * np.std(y_tr_real - train_pred)
        out["history"][name] = h.history
        out["train_scores"][name] = score(y_tr_real, train_pred)

    np.random.seed(42); keras.utils.set_random_seed(42)       # same order as the perceptron/NN notebook
    dense = {}
    for name, hidden in [("Perceptron", []), ("Neural Network", [16, 8])]:
        dense[name] = keras.Sequential([keras.Input(shape=(LOOKBACK,))] +
                                       [keras.layers.Dense(h, activation="relu") for h in hidden] +
                                       [keras.layers.Dense(1)])
        dense[name].compile(optimizer="adam", loss="mse")
    for name, m in dense.items():
        fit(name, m, X_tr, X_va, X_te)

    # LSTM: same recipe as the LSTM notebook (seed 42, LSTM(16) -> Dense(1))
    np.random.seed(42); keras.utils.set_random_seed(42)
    lstm = keras.Sequential([keras.Input(shape=(LOOKBACK, 1)), keras.layers.LSTM(16), keras.layers.Dense(1)])
    lstm.compile(optimizer="adam", loss="mse")
    seq = lambda X: X.reshape(-1, LOOKBACK, 1)
    fit("LSTM", lstm, seq(X_tr), seq(X_va), seq(X_te))

    out["scores"] = {k: score(actual, p) for k, p in out["preds"].items()}
    return out


def style_fig(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


# ---------------------------------------------------------------- sidebar
df = load_data()
st.sidebar.title("Filters")
indicator = st.sidebar.selectbox("Indicator", MACRO + [f"{i} close" for i in INDICES])
dmin, dmax = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.slider("Date range (Explore tab)", min_value=dmin, max_value=dmax,
                               value=(dmin, dmax), format="MMM YYYY")
models = st.sidebar.multiselect("Models to show", MODELS, default=MODELS)
horizon = st.sidebar.radio("Forecast horizon (months ahead)", [1, 3, 6], horizontal=True)
st.sidebar.divider()
st.sidebar.caption("**Setup** (same for every model): daily data averaged into months · input = past 6 months · "
                   "70% train / 10% validation / 20% test, in time order · baseline = training average.")

st.title("Finance & Economics Forecasting Dashboard")
st.caption("Explore the indicators, forecast them month by month with four models, and see whether any model "
           "beats a simple baseline.")

start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
daily = get_daily(df, indicator).loc[start:end]
monthly = get_monthly(df, indicator).loc[start:end]

tab1, tab2, tab3, tab4 = st.tabs(["Explore", "Forecast", "Model comparison", "Conclusions"])

# ---------------------------------------------------------------- Tab 1: Explore
with tab1:
    st.subheader(f"{indicator}: {date_range[0]:%b %Y} – {date_range[1]:%b %Y}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Monthly average", f"{monthly.mean():,.2f}")
    c2.metric("Lowest month", f"{monthly.min():,.2f}")
    c3.metric("Highest month", f"{monthly.max():,.2f}")
    c4.metric("Month-to-month autocorrelation", f"{monthly.autocorr(1):.2f}",
              help="How similar each month is to the previous one. Real economic data is usually close to 1.")

    show_daily = st.toggle("Show daily values behind the monthly average", value=True)
    fig = go.Figure()
    if show_daily:
        fig.add_trace(go.Scatter(x=daily.index, y=daily.values, name="Daily", mode="lines",
                                 line=dict(width=0.6, color="rgba(31,119,180,0.3)")))
    fig.add_trace(go.Scatter(x=monthly.index, y=monthly.values, name="Monthly average", mode="lines+markers",
                             line=dict(width=2.5, color=COLORS["Mean baseline"]), marker=dict(size=5)))
    fig.update_yaxes(title=indicator)
    st.plotly_chart(style_fig(fig, 420), use_container_width=True)
    st.caption("Tip: drag on the chart to zoom, double-click to reset.")

    st.subheader("How the key variables relate (monthly averages)")
    key = df.set_index("Date").loc[start:end, ["Close Price"] + MACRO].resample("ME").mean()
    key.columns = ["Close Price", "Unemployment", "Inflation", "GDP Growth", "Interest Rate"]
    c1, c2 = st.columns([3, 2])
    heat = px.imshow(key.corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     aspect="auto")
    c1.plotly_chart(style_fig(heat, 420), use_container_width=True)
    c2.info("**What to look for:** values near ±1 mean two variables move together. Here every correlation is "
            "weak, so the indicators move largely independently, and each one has little memory of the previous "
            "month. That's why forecasting is hard on this dataset.")

# ---------------------------------------------------------------- Tab 2: Forecast
with tab2:
    if not models:
        st.warning("Pick at least one model in the sidebar.")
    else:
        res = train_models(indicator, horizon)
        st.subheader(f"Predicting {indicator}, {horizon} month(s) ahead, on the 20% test months")

        # metric cards, one column per selected model
        cols = st.columns(len(models))
        base = res["scores"]["Mean baseline"]
        for col, m in zip(cols, models):
            s = res["scores"][m]
            col.markdown(f"**{m}**")
            delta = None if m == "Mean baseline" else f"{s['MAE'] - base['MAE']:+.3f} vs baseline"
            col.metric("MAE", f"{s['MAE']:.3f}", delta=delta, delta_color="inverse")
            col.caption(f"RMSE {s['RMSE']:.3f} · MAPE {s['MAPE (%)']:.2f}%")

        c1, c2 = st.columns([3, 1])
        band_model = c2.selectbox("Show 95% interval for", ["None"] + models,
                                  index=1 + models.index("LSTM") if "LSTM" in models else 0)
        fig = go.Figure()
        d = res["dates"]
        if band_model != "None":
            p, b = res["preds"][band_model], res["band"][band_model]
            fig.add_trace(go.Scatter(x=list(d) + list(d[::-1]), y=list(p + b) + list((p - b)[::-1]),
                                     fill="toself", fillcolor="rgba(148,103,189,0.15)", line=dict(width=0),
                                     name=f"95% interval ({band_model})", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=d, y=res["actual"], name="Actual", mode="lines+markers",
                                 line=dict(color=COLORS["Actual"], width=1.5), marker=dict(size=6)))
        for m in models:
            fig.add_trace(go.Scatter(x=d, y=res["preds"][m], name=m, mode="lines",
                                     line=dict(color=COLORS[m], width=2.5 if m != "Mean baseline" else 2,
                                               dash="dash" if m == "Mean baseline" else "solid")))
        fig.update_yaxes(title=indicator)
        c1.plotly_chart(style_fig(fig, 430), use_container_width=True)
        c2.markdown("**About the models**")
        for m in models:
            c2.caption(f"**{m}:** {MODEL_INFO[m]}")

        st.subheader("Training curves")
        trained = [m for m in models if m in res["history"]]
        if trained:
            curve_model = st.radio("Model", trained, horizontal=True, index=len(trained) - 1)
            h = res["history"][curve_model]
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=h["loss"], name="Train loss", mode="lines"))
            fig.add_trace(go.Scatter(y=h["val_loss"], name="Validation loss", mode="lines"))
            fig.update_xaxes(title="Epoch"); fig.update_yaxes(title="MSE (scaled)")
            st.plotly_chart(style_fig(fig, 320), use_container_width=True)
            st.caption("If validation loss stops improving while training loss keeps falling, the model is "
                       "memorising noise (overfitting). Training stops early once validation loss hasn't improved "
                       "for 10 epochs.")

# ---------------------------------------------------------------- Tab 3: Model comparison
with tab3:
    res = train_models(indicator, horizon)
    st.subheader(f"All models: {indicator}, {horizon} month(s) ahead")
    metric = st.radio("Rank by", ["MAE", "RMSE", "MAPE (%)"], horizontal=True)
    table = pd.DataFrame(res["scores"]).T.loc[MODELS].sort_values(metric)

    c1, c2 = st.columns([2, 3])
    c1.dataframe(table.style.format("{:.3f}").highlight_min(axis=0, color="#c6efce"), use_container_width=True)
    best = table.index[0]
    base_val = table.loc["Mean baseline", metric]
    beaten = [m for m in table.index if m != "Mean baseline" and table.loc[m, metric] < base_val]
    if beaten:
        c1.success(f"Best: **{best}**. Beat the baseline on {metric}: {', '.join(beaten)}.")
    else:
        c1.warning(f"Best: **{best}**. No model beats the mean baseline on {metric}.")

    bar = px.bar(table.reset_index().rename(columns={"index": "Model"}), x=metric, y="Model", orientation="h",
                 color="Model", color_discrete_map=COLORS, text=table[metric].round(3).values)
    bar.add_vline(x=base_val, line_dash="dash", line_color=COLORS["Mean baseline"],
                  annotation_text="baseline", annotation_position="top")
    bar.update_layout(showlegend=False, yaxis=dict(categoryorder="total descending"))
    c2.plotly_chart(style_fig(bar, 320), use_container_width=True)

    st.subheader("Train vs. test error (overfitting check)")
    tt = pd.DataFrame({"Train MAE": {m: res["train_scores"][m]["MAE"] for m in MODELS},
                       "Test MAE": {m: res["scores"][m]["MAE"] for m in MODELS}}).reset_index(names="Model")
    tt = tt.melt(id_vars="Model", var_name="Set", value_name="MAE")
    fig = px.bar(tt, x="Model", y="MAE", color="Set", barmode="group", text=tt["MAE"].round(3))
    st.plotly_chart(style_fig(fig, 340), use_container_width=True)
    st.caption("A model with much lower train error than test error has memorised the training months.")

# ---------------------------------------------------------------- Tab 4: Conclusions
with tab4:
    res_u = train_models("Unemployment Rate (%)", 1)
    s = pd.DataFrame(res_u["scores"]).T.loc[MODELS]
    st.subheader("Key takeaways (unemployment, next month)")
    c = st.columns(4)
    for col, m in zip(c, MODELS):
        col.metric(m, f"MAE {s.loc[m, 'MAE']:.3f}")
    st.markdown("""
- **No model beats the mean baseline.** The LSTM, perceptron and neural network all have higher error than simply
  predicting the training average.
- **More complexity doesn't help.** The data has no month-to-month pattern, so there is nothing for a model to learn.
  Try other indicators and horizons in the sidebar: the result is the same.
- **This confirms our EDA:** the dataset is synthetic. Values jump unrealistically and the indicators aren't related
  to each other.

**Future direction:** run the same pipeline on real data (S&P 500 prices and FRED macro indicators such as
unemployment, CPI and the Fed funds rate). Real unemployment changes slowly from month to month, so the models would
have patterns to learn.
""")

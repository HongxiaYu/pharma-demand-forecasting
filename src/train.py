import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import csv
from datetime import datetime

from config import get_active_data_path, update_active_traning_config

def safe_float(value: Any) -> float:
    if isinstance(value, complex):
        if value.imag != 0:
            raise ValueError("Cannot convert complex value with non-zero imaginary part to float")
        value = value.real
    if isinstance(value, np.generic):
        value = value.item()
    return float(value)


def ensure_datetime_series(values: Any) -> pd.Series:
    series = pd.Series(values)
    return pd.to_datetime(series.astype(str), errors="coerce")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.weekday
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    # Map season to numeric values (handle multiple season names from generator)
    season_map = {"winter": 1.0, "spring": 0.8, "summer": 0.5, "autumn": 0.9, "other": 0.6}
    df["season"] = df["season"].map(season_map).fillna(0.0)

    for col in ["holiday", "promotion"]:
        if col not in df.columns:
            df[col] = 0

    df["prev_sales"] = df.groupby("medicine")["sales"].shift(1)
    df["prev_sales"] = df.groupby("medicine")["prev_sales"].transform(lambda x: x.bfill())
    df["sales_7d_avg"] = df.groupby("medicine")["sales"].transform(
        lambda x: x.shift(1).rolling(window=7, min_periods=1).mean()
    ).fillna(0)

    return df


def train_prophet(df: pd.DataFrame) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    try:
        from prophet import Prophet
    except Exception:
        return None, None, None

    dfp = df[["date", "sales", "holiday", "promotion"]].copy()
    dfp.columns = ["ds", "y", "holiday", "promotion"]
    dfp["ds"] = pd.to_datetime(dfp["ds"])
    dfp = dfp.sort_values("ds")

    split = int(len(dfp) * 0.8)
    train = dfp.iloc[:split]
    test = dfp.iloc[split:]

    model = Prophet()
    model.add_regressor("holiday")
    model.add_regressor("promotion")
    model.fit(train)

    future = model.make_future_dataframe(periods=len(test), freq="D")
    # attach holiday/promotion values for full horizon
    regs = pd.concat([train[["holiday", "promotion"]], test[["holiday", "promotion"]]], ignore_index=True)
    future = future.reset_index(drop=True).join(regs.reset_index(drop=True))

    forecast = model.predict(future)
    train_pred = forecast.iloc[: len(train)]["yhat"].values
    test_pred = forecast.iloc[-len(test):]["yhat"].values

    # prepare prediction payload
    preds_list = []
    test_dates = test["ds"].dt.strftime("%Y-%m-%d").tolist()
    for d, a, p in zip(test_dates, test["y"].tolist(), test_pred.tolist()):
        preds_list.append({"date": d, "actual": safe_float(a), "predicted": safe_float(p)})

    metrics = {
        "train_rmse": math.sqrt(mean_squared_error(np.asarray(train["y"].astype(float), dtype=float), np.asarray(train_pred, dtype=float))),
        "train_mae": mean_absolute_error(np.asarray(train["y"].astype(float), dtype=float), np.asarray(train_pred, dtype=float)),
        "train_r2": r2_score(np.asarray(train["y"].astype(float), dtype=float), np.asarray(train_pred, dtype=float)),
        "test_rmse": math.sqrt(mean_squared_error(np.asarray(test["y"].astype(float), dtype=float), np.asarray(test_pred, dtype=float))),
        "test_mae": mean_absolute_error(np.asarray(test["y"].astype(float), dtype=float), np.asarray(test_pred, dtype=float)),
        "test_r2": r2_score(np.asarray(test["y"].astype(float), dtype=float), np.asarray(test_pred, dtype=float)),
    }
    return model, metrics, preds_list


def train_arima(df: pd.DataFrame) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except Exception:
        return None, None, None

    series = df.set_index("date")["sales"].astype(float)
    split = int(len(series) * 0.8)
    train = series.iloc[:split]
    test = series.iloc[split:]

    model = ARIMA(train, order=(1, 1, 1))
    fit = model.fit()

    train_pred = fit.predict(start=train.index[0], end=train.index[-1])
    test_pred = fit.forecast(steps=len(test))

    # prepare prediction payload
    preds_list = []
    test_dates = [d.strftime("%Y-%m-%d") for d in test.index]
    for d, a, p in zip(test_dates, test.values.tolist(), test_pred.tolist()):
        preds_list.append({"date": d, "actual": safe_float(a), "predicted": safe_float(p)})

    metrics = {
        "train_rmse": math.sqrt(mean_squared_error(np.asarray(train.astype(float), dtype=float), np.asarray(train_pred, dtype=float))),
        "train_mae": mean_absolute_error(np.asarray(train.astype(float), dtype=float), np.asarray(train_pred, dtype=float)),
        "train_r2": r2_score(np.asarray(train.astype(float), dtype=float), np.asarray(train_pred, dtype=float)),
        "test_rmse": math.sqrt(mean_squared_error(np.asarray(test.astype(float), dtype=float), np.asarray(test_pred, dtype=float))),
        "test_mae": mean_absolute_error(np.asarray(test.astype(float), dtype=float), np.asarray(test_pred, dtype=float)),
        "test_r2": r2_score(np.asarray(test.astype(float), dtype=float), np.asarray(test_pred, dtype=float)),
    }
    return fit, metrics, preds_list


def train_lstm(df: pd.DataFrame, seq_length: int = 7) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    try:
        import keras
        EarlyStopping = keras.callbacks.EarlyStopping
        Dense = keras.layers.Dense
        LSTM = keras.layers.LSTM
        Sequential = keras.models.Sequential
    except Exception:
        return None, None, None

    series = df.sort_values("date")["sales"].astype(float).values
    sequences = []
    targets = []
    for i in range(seq_length, len(series)):
        sequences.append(series[i - seq_length : i])
        targets.append(series[i])

    if len(sequences) < 2:
        return None, None, None

    X = np.array(sequences).reshape(-1, seq_length, 1)
    y = np.array(targets)
    split = int(len(X) * 0.8)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential([
        LSTM(32, input_shape=(seq_length, 1)),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=16,
        callbacks=[early_stop],
        verbose="0",
    )

    train_pred = model.predict(X_train).flatten()
    test_pred = model.predict(X_test).flatten()
    # prepare prediction payload
    preds_list = []
    # compute test dates corresponding to the sequence-based test set
    df_dates = ensure_datetime_series(df.loc[df.sort_values("date").index, "date"]).reset_index(drop=True)
    split = int(len(X) * 0.8)
    test_date_indices = list(range(seq_length + split, seq_length + split + len(y_test)))
    test_dates = df_dates.take(test_date_indices).dt.strftime("%Y-%m-%d").tolist()
    for d, a, p in zip(test_dates, y_test.tolist(), test_pred.tolist()):
        preds_list.append({"date": d, "actual": safe_float(a), "predicted": safe_float(p)})

    metrics = {
        "train_rmse": math.sqrt(mean_squared_error(np.asarray(y_train, dtype=float), np.asarray(train_pred, dtype=float))),
        "train_mae": mean_absolute_error(np.asarray(y_train, dtype=float), np.asarray(train_pred, dtype=float)),
        "train_r2": r2_score(np.asarray(y_train, dtype=float), np.asarray(train_pred, dtype=float)),
        "test_rmse": math.sqrt(mean_squared_error(np.asarray(y_test, dtype=float), np.asarray(test_pred, dtype=float))),
        "test_mae": mean_absolute_error(np.asarray(y_test, dtype=float), np.asarray(test_pred, dtype=float)),
        "test_r2": r2_score(np.asarray(y_test, dtype=float), np.asarray(test_pred, dtype=float)),
    }
    return model, metrics, preds_list


if __name__ == "__main__":
    # local imports used only for training block
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    import pickle

    traning_data_path = get_active_data_path()
    training_start = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Load data
    df = pd.read_csv(traning_data_path)
    df = build_features(df)

    feature_columns = [
        "month",
        "season",
        "holiday",
        "promotion",
        "prev_sales",
        "weekday",
        "is_weekend",
        "sales_7d_avg",
    ]

    x = df[feature_columns]
    y = df["sales"]

    # Impute or fill any remaining missing values so sklearn estimators won't error on NaNs
    # Use backward-fill then replace remaining NaNs with 0, and ensure numeric dtype
    x = x.bfill().fillna(0)
    try:
        x = x.astype(float)
    except Exception:
        # if conversion fails, coerce problematic columns individually
        for c in x.columns:
            x[c] = pd.to_numeric(x[c], errors="coerce").fillna(0)
    y = pd.to_numeric(y, errors="coerce").fillna(0).astype(float)

    # time-ordered split
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=False)

    # compute train/test split info (dates and sizes when available)
    try:
        train_dates = pd.Series(df.loc[x_train.index, "date"], index=x_train.index).astype(str)
        test_dates = pd.Series(df.loc[x_test.index, "date"], index=x_test.index).astype(str)
        split_info = {
            "train_start": train_dates.min(),
            "train_end": train_dates.max(),
            "test_start": test_dates.min(),
            "test_end": test_dates.max(),
            "train_size": len(x_train),
            "test_size": len(x_test),
        }
    except Exception:
        split_info = {"train_size": len(x_train), "test_size": len(x_test)}

    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42),
    }

    all_metrics = {}
    best_model_name = None
    best_model_obj = None
    best_score = float("-inf")

    for name, model in models.items():
        t0 = time.time()
        model.fit(x_train, y_train)
        elapsed = time.time() - t0

        pred_train = model.predict(x_train)
        pred_test = model.predict(x_test)

        candidate_metrics = {
            "train_rmse": math.sqrt(mean_squared_error(np.asarray(y_train, dtype=float), np.asarray(pred_train, dtype=float))),
            "train_mae": mean_absolute_error(np.asarray(y_train, dtype=float), np.asarray(pred_train, dtype=float)),
            "train_r2": r2_score(np.asarray(y_train, dtype=float), np.asarray(pred_train, dtype=float)),
            "test_rmse": math.sqrt(mean_squared_error(np.asarray(y_test, dtype=float), np.asarray(pred_test, dtype=float))),
            "test_mae": mean_absolute_error(np.asarray(y_test, dtype=float), np.asarray(pred_test, dtype=float)),
            "test_r2": r2_score(np.asarray(y_test, dtype=float), np.asarray(pred_test, dtype=float)),
            "fit_seconds": elapsed,
            "params": getattr(model, "get_params", lambda: {})(),
            "split": split_info,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        }
        all_metrics[name] = candidate_metrics
        # save small prediction payload for reporting (dates + actual + predicted)
        try:
            test_dates = ensure_datetime_series(df.loc[x_test.index, "date"]).dt.strftime("%Y-%m-%d").tolist()
        except Exception:
            test_dates = [str(i) for i in range(len(pred_test))]
        preds_list = [
            {"date": d, "actual": float(a), "predicted": float(p)}
            for d, a, p in zip(test_dates, y_test.tolist(), pred_test.tolist())
        ]
        all_metrics[name]["predictions"] = preds_list

        if candidate_metrics["test_r2"] > best_score:
            best_score = candidate_metrics["test_r2"]
            best_model_name = name
            best_model_obj = model

    # Try optional time-series models
    try:
        m_prophet, m_prophet_metrics, m_prophet_preds = train_prophet(df)
        if m_prophet_metrics is not None:
            # attach consistent fields
            m_prophet_metrics.update({"fit_seconds": None, "params": {}, "split": split_info, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())})
            m_prophet_metrics["predictions"] = m_prophet_preds
            all_metrics["prophet"] = m_prophet_metrics
            if m_prophet_metrics["test_r2"] > best_score:
                best_score = m_prophet_metrics["test_r2"]
                best_model_name = "prophet"
                best_model_obj = m_prophet
    except Exception:
        pass

    try:
        m_arima_fit, m_arima_metrics, m_arima_preds = train_arima(df)
        if m_arima_metrics is not None:
            m_arima_metrics.update({"fit_seconds": None, "params": {}, "split": split_info, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())})
            m_arima_metrics["predictions"] = m_arima_preds
            all_metrics["arima"] = m_arima_metrics
            if m_arima_metrics["test_r2"] > best_score:
                best_score = m_arima_metrics["test_r2"]
                best_model_name = "arima"
                best_model_obj = m_arima_fit
    except Exception:
        pass

    try:
        m_lstm, m_lstm_metrics, m_lstm_preds = train_lstm(df)
        if m_lstm_metrics is not None:
            m_lstm_metrics.update({"fit_seconds": None, "params": {}, "split": split_info, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())})
            m_lstm_metrics["predictions"] = m_lstm_preds
            all_metrics["lstm"] = m_lstm_metrics
            if m_lstm_metrics["test_r2"] > best_score:
                best_score = m_lstm_metrics["test_r2"]
                best_model_name = "lstm"
                best_model_obj = m_lstm
    except Exception:
        pass

    # persist outputs
    out_dir = Path(traning_data_path).parent
    
    # Save best model (try pickle, fallback to model.save for Keras)
    best_model_path = None
    if best_model_obj is not None and best_model_name is not None:
        try:
            best_model_path = out_dir / f"model_{best_model_name}.pkl"
            with open(best_model_path, "wb") as f:
                pickle.dump(best_model_obj, f)
        except Exception:
            # try Keras save
            try:
                best_model_path = out_dir / f"model_{best_model_name}_keras"
                best_model_obj.save(str(best_model_path))
            except Exception:
                best_model_path = None

    # write metrics json
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"best_model": best_model_name, "models": all_metrics}, f, indent=2)

    # write csv leaderboard
    try:
        csv_path = out_dir / "metrics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            header = [
                "model",
                "train_rmse",
                "train_mae",
                "train_r2",
                "test_rmse",
                "test_mae",
                "test_r2",
                "fit_seconds",
                "params",
            ]
            writer.writerow(header)
            for mname, mm in all_metrics.items():
                writer.writerow([
                    mname,
                    mm.get("train_rmse"),
                    mm.get("train_mae"),
                    mm.get("train_r2"),
                    mm.get("test_rmse"),
                    mm.get("test_mae"),
                    mm.get("test_r2"),
                    mm.get("fit_seconds"),
                    json.dumps(mm.get("params", {}), default=str),
                ])
    except Exception:
        csv_path = None

    print(f"Best model: {best_model_name}")
    if best_model_path:
        print(f"Best model saved as {best_model_path}")
    print(f"Metrics saved as {metrics_path}")
    if csv_path:
        print(f"CSV leaderboard saved as {csv_path}")

    # Generate visual dashboard (graphs + data table)
    try:
        report_path = out_dir / "report.html"

        # Summary dataframe for table
        summary_rows = []
        for mname, mm in all_metrics.items():
            summary_rows.append(
                {
                    "model": mname,
                    "test_rmse": mm.get("test_rmse"),
                    "test_mae": mm.get("test_mae"),
                    "test_r2": mm.get("test_r2"),
                    "fit_seconds": mm.get("fit_seconds"),
                }
            )
        update_active_traning_config(str(best_model_path), 
                                     training_info={
                                         "path": str(out_dir),
                                         "best_model": str(best_model_name),
                                         "training_data": str(traning_data_path),
                                         "training_start": training_start,
                                         "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                         "models": summary_rows,
                                         })

        df_summary = pd.DataFrame(summary_rows).set_index("model")

        # Bar chart of test RMSE
        fig1_path = out_dir / "metrics_test_rmse.png"
        plt.figure(figsize=(8, 4))
        df_summary["test_rmse"].plot(kind="bar", title="Test RMSE by model")
        plt.tight_layout()
        plt.savefig(fig1_path)
        plt.close()

        # Per-model prediction plots and tables
        model_figs = {}
        for mname, mm in all_metrics.items():
            preds = mm.get("predictions")
            if not preds:
                continue
            df_preds = pd.DataFrame(preds)
            fig_path = out_dir / f"preds_{mname}.png"
            plt.figure(figsize=(10, 4))
            plt.plot(df_preds["date"], df_preds["actual"], label="actual")
            plt.plot(df_preds["date"], df_preds["predicted"], label="predicted")
            plt.xticks(rotation=45)
            plt.title(f"Actual vs Predicted (test) - {mname}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_path)
            plt.close()
            model_figs[mname] = fig_path

        # Write HTML report with a 3-tab panel under the summary
        html_parts = [
            "<html><head><meta charset='utf-8'><title>Training Report</title>",
            # KaTeX for math rendering
            "<link rel=\"stylesheet\" href=\"https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css\">",
            "<style>body{font-family:Arial,Helvetica,sans-serif;padding:16px} .tabs{margin-top:16px;}",
            ".tab-buttons{display:flex;gap:8px}",
            ".tab-buttons button{padding:8px 12px;border:1px solid #ccc;background:#f7f7f7;cursor:pointer}",
            ".tab-buttons button.active{background:#e7f0ff;border-bottom:2px solid #2a6fdb}",
            ".tab-content{border:1px solid #ddd;padding:12px;margin-top:8px}",
            "table{border-collapse:collapse;width:100%} td,th{border:1px solid #ddd;padding:8px}",
            "</style></head><body>"
        ]
        html_parts.append(f"<h1>Training Report - Best model: {best_model_name}</h1>")
        html_parts.append("<h2>Metrics Summary</h2>")
        html_parts.append(df_summary.to_html(classes='table table-striped'))
        html_parts.append("<h2>Test RMSE by model</h2>")
        html_parts.append(f"<img src='{os.path.basename(fig1_path)}' alt='test_rmse'/>")

        # Prepare tabbed panel (limit to first three models)
        model_names = list(all_metrics.keys())[:3]
        html_parts.append("<div class='tabs'>")
        # buttons
        html_parts.append("<div class='tab-buttons'>")
        for i, mname in enumerate(model_names):
            cls = 'active' if i == 0 else ''
            html_parts.append(f"<button class='{cls}'>{mname}</button>")
        html_parts.append("</div>")

        # tab contents
        for i, mname in enumerate(model_names):
            display = 'block' if i == 0 else 'none'
            html_parts.append(f"<div id='{mname}' class='tab-content' style='display:{display}'>")
            mm = all_metrics.get(mname, {})
            html_parts.append(f"<h3>Metrics - {mname}</h3>")
            html_parts.append("<ul>")
            html_parts.append(f"<li>Test RMSE: {mm.get('test_rmse')}</li>")
            html_parts.append(f"<li>Test MAE: {mm.get('test_mae')}</li>")
            html_parts.append(f"<li>Test R2: {mm.get('test_r2')}</li>")
            html_parts.append(f"<li>Fit seconds: {mm.get('fit_seconds')}</li>")
            html_parts.append("</ul>")

            # model info
            params = mm.get('params', {})
            split = mm.get('split')
            saved_at = mm.get('saved_at')
            html_parts.append("<h4>Model Info</h4>")
            if params:
                html_parts.append("<h5>Hyperparameters</h5>")
                html_parts.append(f"<pre>{json.dumps(params, indent=2, default=str)}</pre>")
            if split:
                html_parts.append("<h5>Train/Test Split</h5>")
                try:
                    html_parts.append(f"<p>{split.get('train_start')} → {split.get('train_end')} (train: {split.get('train_size')})<br/>{split.get('test_start')} → {split.get('test_end')} (test: {split.get('test_size')})</p>")
                except Exception:
                    html_parts.append(f"<pre>{json.dumps(split, indent=2, default=str)}</pre>")
            if saved_at:
                html_parts.append(f"<p>Saved at: {saved_at}</p>")

            # metric formulas
            html_parts.append("<h4>Metric Formulas</h4>")
            html_parts.append(r"<p>$$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$</p>")
            html_parts.append(r"<p>$$\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}$$</p>")
            html_parts.append(r"<p>$$\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|$$</p>")

            # plot if exists
            fig = model_figs.get(mname)
            if fig:
                html_parts.append(f"<img src='{os.path.basename(fig)}' style='max-width:100%;height:auto' alt='preds_{mname}'/>")

            # predictions
            preds = mm.get('predictions')
            if preds:
                dfp = pd.DataFrame(preds)
                html_parts.append(f"<h4>Predictions (test) - {mname}</h4>")
                html_parts.append(dfp.to_html(index=False))

            html_parts.append("</div>")

        # finalize tab container and attach JS
        html_parts.append("</div>")
        js = '''
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"></script>
<script>
document.addEventListener("DOMContentLoaded", function(){
  if(window.renderMathInElement){
    renderMathInElement(document.body, {delimiters: [{left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false}]});
  }
  document.querySelectorAll('.tab-buttons button').forEach(function(btn){
    btn.addEventListener('click', function(){
      var id = this.textContent;
      document.querySelectorAll('.tab-content').forEach(function(c){ c.style.display='none'; });
      document.querySelectorAll('.tab-buttons button').forEach(function(b){ b.classList.remove('active'); });
      var el = document.getElementById(id);
      if(el) el.style.display = 'block';
      this.classList.add('active');
    });
  });
});
</script>
'''
        html_parts.append(js)
        html_parts.append("</body></html>")
        # copy images into output dir referenced by HTML
        # images already saved to out_dir
        with open(report_path, "w", encoding="utf-8") as hf:
            hf.write("\n".join(html_parts))

        print(f"Report generated: {report_path}")
    except Exception as e:
        print(f"Failed to generate report HTML: {e}")

    # Optional session task update removed; not required for runtime.

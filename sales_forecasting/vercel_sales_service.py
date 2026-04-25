from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from sales_forecasting_system import SalesPredictorSystem


def _to_float(value: Any) -> float:
    return float(value) if value is not None else 0.0


def _compact_series(dates: pd.Series, values: pd.Series, max_points: int = 120) -> Dict[str, list]:
    if len(values) <= max_points:
        sampled = pd.DataFrame({"date": dates, "value": values})
    else:
        idx = np.linspace(0, len(values) - 1, max_points).astype(int)
        sampled = pd.DataFrame({"date": dates.iloc[idx], "value": values.iloc[idx]})

    return {
        "labels": sampled["date"].astype(str).tolist(),
        "values": sampled["value"].astype(float).round(3).tolist(),
    }


def analyze_sales_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    system = SalesPredictorSystem("in_memory.csv")
    results = system.run_pipeline_from_dataframe(
        df,
        output_dir="outputs",
        generate_artifacts=False,
        verbose=False,
    )

    raw = system.raw_data.copy()
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    sales_over_time = raw.groupby("date")["ventes"].sum().sort_index()
    sales_by_product = raw.groupby("produit")["ventes"].sum().sort_values(ascending=False)
    sales_by_region = raw.groupby("region")["ventes"].sum().sort_values(ascending=False)
    residuals = system.best_result.y_true - system.best_result.y_pred

    return {
        "summary": {
            "rows": int(len(raw)),
            "columns": int(raw.shape[1]),
            "date_min": str(raw["date"].min().date()),
            "date_max": str(raw["date"].max().date()),
            "best_model": results["best_model"],
            "best_mae": round(_to_float(results["best_mae"]), 3),
            "best_rmse": round(_to_float(results["best_rmse"]), 3),
        },
        "missing_values": raw.isna().sum().astype(int).to_dict(),
        "target_stats": {
            "mean": round(_to_float(raw["ventes"].mean()), 3),
            "median": round(_to_float(raw["ventes"].median()), 3),
            "std": round(_to_float(raw["ventes"].std()), 3),
            "min": round(_to_float(raw["ventes"].min()), 3),
            "max": round(_to_float(raw["ventes"].max()), 3),
        },
        "model_comparison": [
            {
                "modele": str(row["modele"]),
                "MAE": round(_to_float(row["MAE"]), 3),
                "RMSE": round(_to_float(row["RMSE"]), 3),
            }
            for _, row in results["comparison"].iterrows()
        ],
        "charts": {
            "sales_over_time": _compact_series(
                sales_over_time.index.to_series().reset_index(drop=True),
                sales_over_time.reset_index(drop=True),
            ),
            "sales_by_product": {
                "labels": sales_by_product.index.astype(str).tolist(),
                "values": sales_by_product.astype(float).round(3).tolist(),
            },
            "sales_by_region": {
                "labels": sales_by_region.index.astype(str).tolist(),
                "values": sales_by_region.astype(float).round(3).tolist(),
            },
            "actual_vs_predicted": {
                "labels": list(range(1, len(system.best_result.y_true) + 1)),
                "actual": pd.Series(system.best_result.y_true).astype(float).round(3).tolist(),
                "predicted": pd.Series(system.best_result.y_pred).astype(float).round(3).tolist(),
            },
            "residuals": pd.Series(residuals).astype(float).round(3).tolist(),
        },
    }


def predict_sales_row(df: pd.DataFrame, payload: Dict[str, Any]) -> Dict[str, Any]:
    system = SalesPredictorSystem("in_memory.csv")
    system.run_pipeline_from_dataframe(
        df,
        output_dir="outputs",
        generate_artifacts=False,
        verbose=False,
    )

    row_df = pd.DataFrame([payload])
    prediction = float(system.predict_new_data(row_df)[0])

    return {
        "best_model": system.best_model_name,
        "prediction": round(prediction, 3),
        "input": payload,
    }

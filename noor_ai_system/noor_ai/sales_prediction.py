from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from noor_ai.data_pipeline import DataPipeline

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover - optional production dependency
    XGBRegressor = None

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover - optional production dependency
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None


@dataclass
class SalesModelResult:
    name: str
    model: object
    mae: float
    rmse: float
    predictions: np.ndarray


class SalesPredictor:
    """Train XGBoost and LSTM sales models, then expose production predictions."""

    target_col = "ventes"

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.feature_columns: List[str] = []
        self.pipeline: Optional[Pipeline] = None
        self.best_result: Optional[SalesModelResult] = None
        self.metrics: Dict[str, float] = {}
        self.training_frame: Optional[pd.DataFrame] = None

    def train(self, sales_df: pd.DataFrame) -> Dict[str, float]:
        data = sales_df.sort_values("date").reset_index(drop=True)
        pipeline_helper = DataPipeline(Path("sales_data.csv"), Path("data/images"), Path("data/documents"))
        train_df, test_df = pipeline_helper.split_time(data)
        self.training_frame = train_df

        xgb_result = self._train_xgboost(train_df, test_df)
        candidates = [xgb_result]
        lstm_result = self._train_lstm(train_df, test_df)
        if lstm_result is not None:
            candidates.append(lstm_result)

        self.best_result = min(candidates, key=lambda result: result.rmse)
        self.metrics = {
            "mae": float(self.best_result.mae),
            "rmse": float(self.best_result.rmse),
            "xgboost_mae": float(xgb_result.mae),
            "xgboost_rmse": float(xgb_result.rmse),
        }
        if lstm_result is not None:
            self.metrics["lstm_mae"] = float(lstm_result.mae)
            self.metrics["lstm_rmse"] = float(lstm_result.rmse)

        joblib.dump(
            {
                "pipeline": self.pipeline,
                "feature_columns": self.feature_columns,
                "metrics": self.metrics,
                "best_model": self.best_result.name,
                "training_frame": self.training_frame,
            },
            self.artifacts_dir / "sales_model.joblib",
        )
        return self.metrics

    def load(self) -> bool:
        path = self.artifacts_dir / "sales_model.joblib"
        if not path.exists():
            return False
        payload = joblib.load(path)
        self.pipeline = payload["pipeline"]
        self.feature_columns = payload["feature_columns"]
        self.metrics = payload.get("metrics", {})
        self.training_frame = payload.get("training_frame")
        self.best_result = SalesModelResult(
            name=payload.get("best_model", "XGBoost"),
            model=self.pipeline,
            mae=float(self.metrics.get("mae", 0.0)),
            rmse=float(self.metrics.get("rmse", 0.0)),
            predictions=np.array([]),
        )
        return True

    def predict(self, records: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            if not self.load():
                raise RuntimeError("No trained sales model found. Train the pipeline first.")

        data = records.copy()
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        if self.training_frame is not None and self.target_col not in data.columns:
            data[self.target_col] = float(self.training_frame[self.target_col].median())
        elif self.target_col not in data.columns:
            data[self.target_col] = 0.0

        helper = DataPipeline(Path("sales_data.csv"), Path("data/images"), Path("data/documents"))
        featured = helper.engineer_sales_features(data)
        return self.pipeline.predict(featured[self.feature_columns])

    def _train_xgboost(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> SalesModelResult:
        self.feature_columns = [column for column in train_df.columns if column not in [self.target_col, "date"]]
        X_train = train_df[self.feature_columns]
        y_train = train_df[self.target_col]
        X_test = test_df[self.feature_columns]
        y_test = test_df[self.target_col]

        categorical_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
        numeric_cols = [column for column in X_train.columns if column not in categorical_cols]
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical_cols),
            ]
        )
        estimator = (
            XGBRegressor(
                objective="reg:squarederror",
                n_estimators=350,
                learning_rate=0.04,
                max_depth=5,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=1,
            )
            if XGBRegressor is not None
            else GradientBoostingRegressor(n_estimators=250, learning_rate=0.04, max_depth=4, random_state=42)
        )
        self.pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        self.pipeline.fit(X_train, y_train)
        predictions = self.pipeline.predict(X_test)
        return self._result("XGBoost" if XGBRegressor is not None else "HistGradientBoosting", self.pipeline, y_test, predictions)

    def _train_lstm(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Optional[SalesModelResult]:
        if torch is None or len(train_df) < 30:
            return None

        series = train_df.groupby("date")[self.target_col].sum().sort_index().astype("float32").values
        test_series = test_df.groupby("date")[self.target_col].sum().sort_index().astype("float32").values
        if len(series) < 21 or len(test_series) < 2:
            return None

        mean = float(series.mean())
        std = float(series.std() or 1.0)
        scaled = (series - mean) / std
        window = min(14, max(3, len(scaled) // 4))
        X, y = [], []
        for idx in range(window, len(scaled)):
            X.append(scaled[idx - window : idx])
            y.append(scaled[idx])

        dataset = TensorDataset(
            torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1),
            torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(-1),
        )
        loader = DataLoader(dataset, batch_size=16, shuffle=True)
        model = _SalesLSTM(hidden_size=32)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        loss_fn = nn.MSELoss()

        model.train()
        for _epoch in range(45):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()

        history = list(scaled[-window:])
        forecasts: List[float] = []
        model.eval()
        with torch.no_grad():
            for _ in range(len(test_series)):
                batch = torch.tensor([history[-window:]], dtype=torch.float32).unsqueeze(-1)
                pred = float(model(batch).item())
                history.append(pred)
                forecasts.append(pred * std + mean)

        torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "window": window}, self.artifacts_dir / "lstm_sales_model.pt")
        expanded = np.interp(
            np.linspace(0, len(forecasts) - 1, len(test_df)),
            np.arange(len(forecasts)),
            np.array(forecasts),
        )
        return self._result("LSTM", model, test_df[self.target_col], expanded)

    @staticmethod
    def _result(name: str, model: object, y_true: pd.Series, predictions: np.ndarray) -> SalesModelResult:
        mae = mean_absolute_error(y_true, predictions)
        rmse = np.sqrt(mean_squared_error(y_true, predictions))
        return SalesModelResult(name=name, model=model, mae=mae, rmse=rmse, predictions=predictions)


if nn is not None:
    class _SalesLSTM(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden_size, 16), nn.ReLU(), nn.Linear(16, 1))

        def forward(self, values):
            output, _state = self.lstm(values)
            return self.head(output[:, -1, :])
else:
    class _SalesLSTM:  # pragma: no cover - placeholder when PyTorch is absent
        pass

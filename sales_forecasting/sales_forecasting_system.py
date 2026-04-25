import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

LOCAL_MPL_DIR = Path(__file__).resolve().parent / ".matplotlib"
LOCAL_MPL_DIR.mkdir(exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(LOCAL_MPL_DIR)

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from pandas.api.types import is_object_dtype, is_string_dtype

warnings.filterwarnings("ignore")

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    from statsmodels.tsa.arima.model import ARIMA

    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False


REQUIRED_COLUMNS = ["date", "produit", "prix", "promotions", "stock", "region", "ventes"]


@dataclass
class ModelResult:
    name: str
    mae: float
    rmse: float
    y_true: np.ndarray
    y_pred: np.ndarray
    model: object


class SalesPredictorSystem:
    def __init__(self, csv_path: str, target_col: str = "ventes") -> None:
        self.csv_path = Path(csv_path)
        self.target_col = target_col
        self.raw_data: Optional[pd.DataFrame] = None
        self.cleaned_data: Optional[pd.DataFrame] = None
        self.featured_data: Optional[pd.DataFrame] = None
        self.train_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.feature_columns: List[str] = []
        self.results: List[ModelResult] = []
        self.best_result: Optional[ModelResult] = None
        self.best_model_name: Optional[str] = None

    # ------------------------------------------------------------------
    # 1. Chargement et exploration
    # ------------------------------------------------------------------
    def load_data(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Fichier introuvable: {self.csv_path}")

        df = pd.read_csv(self.csv_path)
        return self.load_dataframe(df)

    def load_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(
                "Colonnes obligatoires manquantes: " + ", ".join(missing_cols)
            )

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        if df["date"].isna().all():
            raise ValueError("La colonne 'date' ne contient aucune date exploitable.")

        self.raw_data = df
        return df

    def explore_data(self, df: pd.DataFrame) -> None:
        print("\n" + "=" * 70)
        print("EXPLORATION DES DONNEES")
        print("=" * 70)
        print("\nAperçu:")
        print(df.head())
        print("\nDimensions:", df.shape)
        print("\nTypes:")
        print(df.dtypes)
        print("\nValeurs manquantes:")
        print(df.isna().sum())
        print("\nStatistiques numériques:")
        print(df.describe(include=[np.number]))

    # ------------------------------------------------------------------
    # 2. Nettoyage des données
    # ------------------------------------------------------------------
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        data = data.dropna(subset=["date"])
        data = data.drop_duplicates()

        numeric_cols = ["prix", "promotions", "stock", "ventes"]
        for col in numeric_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        for col in numeric_cols:
            median_value = data[col].median()
            data[col] = data[col].fillna(median_value)

        categorical_cols = ["produit", "region"]
        for col in categorical_cols:
            mode_value = data[col].mode(dropna=True)
            replacement = mode_value.iloc[0] if not mode_value.empty else "Inconnu"
            data[col] = data[col].fillna(replacement)

        data = self._clip_outliers_iqr(data, columns=["prix", "promotions", "stock", "ventes"])
        data = data.sort_values("date").reset_index(drop=True)

        self.cleaned_data = data
        return data

    def _clip_outliers_iqr(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        clipped = df.copy()
        for col in columns:
            q1 = clipped[col].quantile(0.25)
            q3 = clipped[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            clipped[col] = clipped[col].clip(lower=lower, upper=upper)
        return clipped

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        data["annee"] = data["date"].dt.year
        data["mois"] = data["date"].dt.month
        data["jour"] = data["date"].dt.day
        data["jour_semaine"] = data["date"].dt.dayofweek
        data["semaine_annee"] = data["date"].dt.isocalendar().week.astype(int)
        data["trimestre"] = data["date"].dt.quarter
        data["weekend"] = (data["jour_semaine"] >= 5).astype(int)
        data["debut_mois"] = data["date"].dt.is_month_start.astype(int)
        data["fin_mois"] = data["date"].dt.is_month_end.astype(int)

        data["mois_sin"] = np.sin(2 * np.pi * data["mois"] / 12)
        data["mois_cos"] = np.cos(2 * np.pi * data["mois"] / 12)
        data["jour_semaine_sin"] = np.sin(2 * np.pi * data["jour_semaine"] / 7)
        data["jour_semaine_cos"] = np.cos(2 * np.pi * data["jour_semaine"] / 7)

        data["prix_stock_ratio"] = data["prix"] / (data["stock"] + 1)
        data["promo_active"] = (data["promotions"] > 0).astype(int)

        data["ventes_lag_1"] = data.groupby(["produit", "region"])["ventes"].shift(1)
        data["ventes_lag_7"] = data.groupby(["produit", "region"])["ventes"].shift(7)
        data["moyenne_mobile_7"] = (
            data.groupby(["produit", "region"])["ventes"]
            .transform(lambda s: s.shift(1).rolling(window=7, min_periods=1).mean())
        )

        data["ventes_lag_1"] = data["ventes_lag_1"].fillna(data["ventes"].median())
        data["ventes_lag_7"] = data["ventes_lag_7"].fillna(data["ventes"].median())
        data["moyenne_mobile_7"] = data["moyenne_mobile_7"].fillna(data["ventes"].median())

        self.featured_data = data
        return data

    # ------------------------------------------------------------------
    # 4. Division train/test
    # ------------------------------------------------------------------
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if len(df) < 10:
            raise ValueError("Pas assez de données pour réaliser un split train/test fiable.")

        split_index = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_index].copy()
        test_df = df.iloc[split_index:].copy()

        if train_df.empty or test_df.empty:
            raise ValueError("Le split train/test a produit un ensemble vide.")

        self.train_df = train_df
        self.test_df = test_df
        return train_df, test_df

    # ------------------------------------------------------------------
    # 5. Modèles
    # ------------------------------------------------------------------
    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        categorical_features = [
            col
            for col in X.columns
            if is_object_dtype(X[col]) or is_string_dtype(X[col])
        ]
        numeric_features = [col for col in X.columns if col not in categorical_features]

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, numeric_features),
                ("cat", categorical_pipeline, categorical_features),
            ]
        )

    def train_regression_models(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> List[ModelResult]:
        feature_cols = [col for col in train_df.columns if col not in [self.target_col, "date"]]
        self.feature_columns = feature_cols

        X_train = train_df[feature_cols]
        y_train = train_df[self.target_col]
        X_test = test_df[feature_cols]
        y_test = test_df[self.target_col]

        preprocessor = self.build_preprocessor(X_train)

        models = {
            "Regression Lineaire": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_split=5,
                random_state=42,
                n_jobs=1,
            ),
        }

        results = []
        for name, estimator in models.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", estimator),
                ]
            )
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            result = self._build_result(name, y_test.to_numpy(), preds, pipeline)
            results.append(result)

        return results

    def train_time_series_model(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> ModelResult:
        train_series = train_df.groupby("date")[self.target_col].sum().sort_index()
        test_series = test_df.groupby("date")[self.target_col].sum().sort_index()

        if STATSMODELS_AVAILABLE and len(train_series) >= 12:
            arima_model = ARIMA(train_series, order=(2, 1, 2))
            fitted = arima_model.fit()
            forecast = fitted.forecast(steps=len(test_series))
            preds_map = pd.Series(forecast.values, index=test_series.index)
            test_dates = test_df["date"]
            aligned_preds = test_dates.map(preds_map).fillna(preds_map.mean()).to_numpy()
            return self._build_result(
                "ARIMA",
                test_df[self.target_col].to_numpy(),
                aligned_preds,
                fitted,
            )

        fallback_value = float(train_series.iloc[-7:].mean()) if len(train_series) >= 7 else float(train_series.mean())
        fallback_preds = np.full(shape=len(test_df), fill_value=fallback_value)
        return self._build_result(
            "Modele Temporel Baseline",
            test_df[self.target_col].to_numpy(),
            fallback_preds,
            {"strategy": "mean_last_values"},
        )

    def _build_result(self, name: str, y_true: np.ndarray, y_pred: np.ndarray, model: object) -> ModelResult:
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        return ModelResult(name=name, mae=mae, rmse=rmse, y_true=y_true, y_pred=y_pred, model=model)

    # ------------------------------------------------------------------
    # 6. Comparaison et sélection
    # ------------------------------------------------------------------
    def compare_models(self, results: List[ModelResult]) -> pd.DataFrame:
        comparison = pd.DataFrame(
            [{"modele": r.name, "MAE": r.mae, "RMSE": r.rmse} for r in results]
        ).sort_values("RMSE")
        print("\n" + "=" * 70)
        print("COMPARAISON DES MODELES")
        print("=" * 70)
        print(comparison.to_string(index=False))
        return comparison

    def select_best_model(self, results: List[ModelResult]) -> ModelResult:
        best = min(results, key=lambda r: r.rmse)
        self.best_result = best
        self.best_model_name = best.name
        print("\nMeilleur modèle sélectionné:", best.name)
        print(f"MAE={best.mae:.3f} | RMSE={best.rmse:.3f}")
        return best

    # ------------------------------------------------------------------
    # 8. Fonction de prédiction
    # ------------------------------------------------------------------
    def predict_new_data(self, new_data: pd.DataFrame) -> np.ndarray:
        if self.best_result is None:
            raise RuntimeError("Aucun modèle n'a encore été entraîné.")

        data = new_data.copy()
        if "date" not in data.columns:
            raise ValueError("La colonne 'date' est obligatoire pour prédire.")

        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        if data["date"].isna().any():
            raise ValueError("Certaines dates de nouvelles données sont invalides.")

        for col in ["prix", "promotions", "stock"]:
            if col not in data.columns:
                raise ValueError(f"Colonne obligatoire manquante dans les nouvelles données: {col}")

        if "produit" not in data.columns:
            data["produit"] = "Inconnu"
        if "region" not in data.columns:
            data["region"] = "Inconnue"

        data[self.target_col] = data.get(self.target_col, np.nan)
        data[self.target_col] = data[self.target_col].fillna(
            self.cleaned_data[self.target_col].median() if self.cleaned_data is not None else 0
        )

        featured = self.engineer_features(data)

        if self.best_model_name in ["ARIMA", "Modele Temporel Baseline"]:
            baseline_value = float(self.train_df[self.target_col].tail(7).mean())
            return np.full(shape=len(featured), fill_value=baseline_value)

        X_new = featured[self.feature_columns]
        return self.best_result.model.predict(X_new)

    # ------------------------------------------------------------------
    # 9. Visualisations
    # ------------------------------------------------------------------
    def plot_system_overview(self, output_dir: Path) -> None:
        if plt is None:
            return
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.axis("off")

        steps = [
            "1. Charger\nCSV ventes",
            "2. Nettoyer\nNA + outliers",
            "3. Features\nTemps + lags",
            "4. Train/Test\nchronologique",
            "5. Modèles\nLR / RF / ARIMA",
            "6. Evaluer\nMAE / RMSE",
            "7. Prédire\nnouvelles données",
        ]

        x_positions = np.linspace(0.06, 0.94, len(steps))
        for i, (x, label) in enumerate(zip(x_positions, steps)):
            ax.text(
                x,
                0.5,
                label,
                ha="center",
                va="center",
                fontsize=11,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#d9edf7", edgecolor="#31708f"),
                transform=ax.transAxes,
            )
            if i < len(steps) - 1:
                ax.annotate(
                    "",
                    xy=(x_positions[i + 1] - 0.06, 0.5),
                    xytext=(x + 0.06, 0.5),
                    xycoords=ax.transAxes,
                    textcoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="->", lw=2, color="#31708f"),
                )

        plt.title("Vue d'ensemble du système de prédiction des ventes", fontsize=14)
        plt.tight_layout()
        plt.savefig(output_dir / "system_overview.png", dpi=150)
        plt.close()

    def plot_model_comparison(self, comparison_df: pd.DataFrame, output_dir: Path) -> None:
        if plt is None:
            return
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].bar(comparison_df["modele"], comparison_df["MAE"], color="#4c72b0")
        axes[0].set_title("Comparaison MAE")
        axes[0].set_ylabel("MAE")
        axes[0].tick_params(axis="x", rotation=20)

        axes[1].bar(comparison_df["modele"], comparison_df["RMSE"], color="#dd8452")
        axes[1].set_title("Comparaison RMSE")
        axes[1].set_ylabel("RMSE")
        axes[1].tick_params(axis="x", rotation=20)

        plt.tight_layout()
        plt.savefig(output_dir / "model_comparison.png", dpi=150)
        plt.close()

    def plot_predictions_vs_actual(self, output_dir: Path) -> None:
        if self.best_result is None or plt is None:
            return

        plt.figure(figsize=(12, 5))
        plt.plot(self.best_result.y_true, label="Réel", linewidth=2)
        plt.plot(self.best_result.y_pred, label="Prédit", linewidth=2)
        plt.title(f"Prédictions vs Réel - {self.best_result.name}")
        plt.xlabel("Observations test")
        plt.ylabel("Ventes")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "predictions_vs_actual.png", dpi=150)
        plt.close()

    # ------------------------------------------------------------------
    # Pipeline complète
    # ------------------------------------------------------------------
    def run_pipeline(self, output_dir: str = "outputs") -> Dict[str, object]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        df = self.load_data()
        return self.run_pipeline_from_dataframe(
            df,
            output_dir=output_dir,
            output_path=output_path,
            generate_artifacts=True,
            verbose=True,
        )

    def run_pipeline_from_dataframe(
        self,
        df: pd.DataFrame,
        output_dir: str = "outputs",
        output_path: Optional[Path] = None,
        generate_artifacts: bool = True,
        verbose: bool = True,
    ) -> Dict[str, object]:
        if output_path is None:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

        df = self.load_dataframe(df)
        if verbose:
            self.explore_data(df)

        cleaned = self.clean_data(df)
        featured = self.engineer_features(cleaned)
        train_df, test_df = self.split_data(featured)

        regression_results = self.train_regression_models(train_df, test_df)
        time_series_result = self.train_time_series_model(train_df, test_df)
        self.results = regression_results + [time_series_result]

        comparison = self.compare_models(self.results)
        self.select_best_model(self.results)

        if generate_artifacts:
            self.plot_system_overview(output_path)
            self.plot_model_comparison(comparison, output_path)
            self.plot_predictions_vs_actual(output_path)
            comparison.to_csv(output_path / "model_comparison.csv", index=False)

        if verbose and generate_artifacts:
            print("\nFichiers générés dans:", output_path.resolve())
            print("- system_overview.png")
            print("- model_comparison.png")
            print("- predictions_vs_actual.png")
            print("- model_comparison.csv")

        return {
            "output_dir": output_path.resolve(),
            "comparison": comparison,
            "best_model": self.best_result.name if self.best_result else None,
            "best_mae": self.best_result.mae if self.best_result else None,
            "best_rmse": self.best_result.rmse if self.best_result else None,
            "generated_files": {
                "system_overview": output_path / "system_overview.png",
                "model_comparison": output_path / "model_comparison.png",
                "predictions_vs_actual": output_path / "predictions_vs_actual.png",
                "comparison_csv": output_path / "model_comparison.csv",
            },
        }


def example_prediction(system: SalesPredictorSystem) -> None:
    future_data = pd.DataFrame(
        {
            "date": ["2026-05-01", "2026-05-02", "2026-05-03"],
            "produit": ["Produit_A", "Produit_B", "Produit_A"],
            "prix": [19.99, 24.50, 18.75],
            "promotions": [0, 10, 5],
            "stock": [120, 85, 95],
            "region": ["Nord", "Sud", "Est"],
        }
    )

    predictions = system.predict_new_data(future_data)
    future_data["prediction_ventes"] = predictions

    print("\n" + "=" * 70)
    print("EXEMPLE DE PREDICTION")
    print("=" * 70)
    print(future_data)


def main() -> None:
    csv_file = "sales_data.csv"

    try:
        system = SalesPredictorSystem(csv_file)
        system.run_pipeline(output_dir="outputs")
        example_prediction(system)
    except FileNotFoundError as exc:
        print(f"Erreur: {exc}")
        print("Ajoutez votre fichier CSV dans le dossier du script avec le nom 'sales_data.csv'.")
    except ValueError as exc:
        print(f"Erreur de validation: {exc}")
    except Exception as exc:
        print(f"Erreur inattendue: {exc}")


if __name__ == "__main__":
    main()

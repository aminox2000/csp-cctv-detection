from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


REQUIRED_SALES_COLUMNS = ["date", "produit", "prix", "promotions", "stock", "region", "ventes"]


@dataclass
class LoadedAssets:
    sales: pd.DataFrame
    image_paths: List[Path]
    documents: List[Tuple[str, str]]


class DataPipeline:
    """Load, clean and enrich sales, image and document data."""

    def __init__(self, sales_csv: Path, images_dir: Path, documents_dir: Path) -> None:
        self.sales_csv = Path(sales_csv)
        self.images_dir = Path(images_dir)
        self.documents_dir = Path(documents_dir)

    def load_assets(self) -> LoadedAssets:
        return LoadedAssets(
            sales=self.load_sales(),
            image_paths=self.load_image_paths(),
            documents=self.load_documents(),
        )

    def load_sales(self) -> pd.DataFrame:
        if not self.sales_csv.exists():
            raise FileNotFoundError(f"Sales CSV not found: {self.sales_csv}")

        df = pd.read_csv(self.sales_csv)
        missing = [column for column in REQUIRED_SALES_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"Missing sales columns: {', '.join(missing)}")
        return df

    def load_image_paths(self) -> List[Path]:
        if not self.images_dir.exists():
            return []
        extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        return sorted(path for path in self.images_dir.rglob("*") if path.suffix.lower() in extensions)

    def load_documents(self) -> List[Tuple[str, str]]:
        if not self.documents_dir.exists():
            return []

        documents: List[Tuple[str, str]] = []
        for path in sorted(self.documents_dir.rglob("*")):
            if path.suffix.lower() in {".txt", ".md", ".csv"} and path.is_file():
                documents.append((str(path), path.read_text(encoding="utf-8", errors="ignore")))
        return documents

    def clean_sales(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data = data.dropna(subset=["date"]).drop_duplicates()

        for column in ["prix", "promotions", "stock", "ventes"]:
            data[column] = pd.to_numeric(data[column], errors="coerce")
            data[column] = data[column].fillna(data[column].median())
            data[column] = self._clip_iqr(data[column])

        for column in ["produit", "region"]:
            mode = data[column].mode(dropna=True)
            data[column] = data[column].fillna(mode.iloc[0] if not mode.empty else "Inconnu")

        return data.sort_values(["date", "produit", "region"]).reset_index(drop=True)

    def engineer_sales_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data["date"] = pd.to_datetime(data["date"], errors="coerce")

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
        data["promo_active"] = (data["promotions"] > 0).astype(int)
        data["promo_intensite"] = data["promotions"] / 100.0
        data["prix_stock_ratio"] = data["prix"] / (data["stock"] + 1.0)

        group_cols = ["produit", "region"]
        median_sales = data["ventes"].median() if "ventes" in data.columns else 0.0
        if "ventes" not in data.columns:
            data["ventes"] = median_sales

        data["ventes_lag_1"] = data.groupby(group_cols)["ventes"].shift(1)
        data["ventes_lag_7"] = data.groupby(group_cols)["ventes"].shift(7)
        data["moyenne_mobile_7"] = data.groupby(group_cols)["ventes"].transform(
            lambda series: series.shift(1).rolling(7, min_periods=1).mean()
        )

        for column in ["ventes_lag_1", "ventes_lag_7", "moyenne_mobile_7"]:
            data[column] = data[column].fillna(median_sales)

        return data

    def prepare_sales(self) -> pd.DataFrame:
        return self.engineer_sales_features(self.clean_sales(self.load_sales()))

    def split_time(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if len(df) < 10:
            raise ValueError("At least 10 sales rows are required for a time split.")

        split_idx = max(1, int(len(df) * (1 - test_size)))
        train = df.iloc[:split_idx].copy()
        test = df.iloc[split_idx:].copy()
        if train.empty or test.empty:
            raise ValueError("The time split produced an empty train or test set.")
        return train, test

    def chunk_documents(self, documents: Iterable[Tuple[str, str]], chunk_size: int = 900, overlap: int = 120) -> List[dict]:
        chunks: List[dict] = []
        step = max(1, chunk_size - overlap)
        for source, text in documents:
            normalized = " ".join(text.split())
            for index, start in enumerate(range(0, len(normalized), step)):
                chunk = normalized[start : start + chunk_size]
                if chunk:
                    chunks.append({"id": f"{source}#{index}", "source": source, "text": chunk})
        return chunks

    @staticmethod
    def _clip_iqr(series: pd.Series) -> pd.Series:
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            return series
        return series.clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

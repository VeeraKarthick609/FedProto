"""
Preprocessing pipeline: clean -> log -> scale -> PCA.
No BENIGN splitting — BENIGN stays as a single class.
"""

import pickle
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, LabelEncoder


class PreprocessingPipeline:
    def __init__(
        self,
        near_constant_threshold: float = 0.995,
        leakage_threshold: float = 0.95,
        pca_variance_ratio: float = 0.99,
        pca_whiten: bool = True,
    ):
        self.near_constant_threshold = near_constant_threshold
        self.leakage_threshold = leakage_threshold
        self.pca_variance_ratio = pca_variance_ratio
        self.pca_whiten = pca_whiten

        self.kept_cols_: Optional[List[str]] = None
        self.skewed_cols_: Optional[List[str]] = None
        self.scaler_: Optional[RobustScaler] = None
        self.pca_: Optional[PCA] = None
        self.label_encoder_: Optional[LabelEncoder] = None
        self.clip_bounds_: Optional[dict] = None
        self.medians_: Optional[dict] = None
        self.output_dim_: Optional[int] = None

    def fit(self, df: pd.DataFrame, label_col: str = "label",
            all_labels: List[str] = None) -> "PreprocessingPipeline":
        labels = df[label_col].copy()
        feature_cols = [c for c in df.columns if c != label_col]
        X = df[feature_cols].copy().astype(np.float64)

        # Drop zero-variance columns
        variances = X.var()
        X = X.drop(columns=variances[variances == 0].index.tolist())

        # Drop near-constant features
        near_const = []
        for col in X.columns:
            if X[col].value_counts(normalize=True).iloc[0] >= self.near_constant_threshold:
                near_const.append(col)
        X = X.drop(columns=near_const)

        # Drop duplicate columns
        X = X.T.drop_duplicates().T

        # Handle infinite + extreme values
        X = X.replace([np.inf, -np.inf], np.nan)
        self.clip_bounds_ = {}
        self.medians_ = {}
        for col in list(X.columns):
            lo = np.nanpercentile(X[col].values, 0.1)
            hi = np.nanpercentile(X[col].values, 99.9)
            self.clip_bounds_[col] = (lo, hi)
            self.medians_[col] = float(np.nanmedian(X[col].values))
            X[col] = X[col].clip(lo, hi).fillna(self.medians_[col])

        # Remove label-leakage features
        temp_le = LabelEncoder()
        if all_labels:
            temp_le.fit(sorted(set(all_labels)))
        else:
            temp_le.fit(sorted(labels.unique()))
        numeric_labels = temp_le.transform(labels)

        leakage_cols = []
        for col in X.columns:
            col_vals = X[col].values.astype(np.float64)
            if np.std(col_vals) == 0:
                continue
            corr = np.abs(np.corrcoef(col_vals, numeric_labels.astype(np.float64))[0, 1])
            if not np.isnan(corr) and corr > self.leakage_threshold:
                leakage_cols.append(col)
        X = X.drop(columns=leakage_cols)

        self.kept_cols_ = list(X.columns)

        # Log-transform heavy-tailed features
        skewness = X.skew()
        self.skewed_cols_ = skewness[skewness.abs() > 2].index.tolist()
        self._log_shifts = {}
        for col in self.skewed_cols_:
            col_min = float(X[col].min())
            self._log_shifts[col] = -col_min if col_min < 0 else 0.0
            if col_min < 0:
                X[col] = X[col] - col_min
            X[col] = np.log1p(X[col])

        # Robust Scaling
        self.scaler_ = RobustScaler()
        X_scaled = self.scaler_.fit_transform(X.values.astype(np.float32))

        # PCA
        self.pca_ = PCA(
            n_components=self.pca_variance_ratio,
            whiten=self.pca_whiten,
            random_state=42,
        )
        X_pca = self.pca_.fit_transform(X_scaled)
        self.output_dim_ = X_pca.shape[1]

        # Fit label encoder (no BENIGN splitting)
        label_set = set(all_labels) if all_labels else set(labels.unique())
        self.label_encoder_ = LabelEncoder()
        self.label_encoder_.fit(sorted(label_set))

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.kept_cols_ is None:
            raise RuntimeError("Pipeline not fitted. Call fit() first.")

        X = df[self.kept_cols_].copy().astype(np.float64)
        X = X.replace([np.inf, -np.inf], np.nan)
        for col in self.kept_cols_:
            lo, hi = self.clip_bounds_[col]
            X[col] = X[col].clip(lo, hi).fillna(self.medians_[col])

        for col in self.skewed_cols_:
            shift = self._log_shifts.get(col, 0.0)
            X[col] = np.log1p(X[col] + shift)

        X_scaled = self.scaler_.transform(X.values.astype(np.float32))
        return self.pca_.transform(X_scaled).astype(np.float32)

    def encode_labels(self, labels: pd.Series) -> np.ndarray:
        return self.label_encoder_.transform(labels)

    def decode_labels(self, ids: np.ndarray) -> np.ndarray:
        return self.label_encoder_.inverse_transform(ids)

    @property
    def label_to_id(self) -> dict:
        return {lbl: int(i) for i, lbl in enumerate(self.label_encoder_.classes_)}

    @property
    def id_to_label(self) -> dict:
        return {int(i): lbl for i, lbl in enumerate(self.label_encoder_.classes_)}

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "PreprocessingPipeline":
        with open(path, "rb") as f:
            return pickle.load(f)

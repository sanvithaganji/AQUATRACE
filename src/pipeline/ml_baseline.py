"""
Phase 7: Isolation Forest ML Baseline on Three-Chamber Hydraulic Features.

Fits StandardScaler + IsolationForest ONLY on normal training runs.
Scores are heuristic anomaly scores (0-100), NOT calibrated probabilities.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.pipeline.fingerprint_features import FEATURE_NAMES, features_dict_to_vector


class ThreeChamberIFBaseline:
    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=random_state,
        )
        self.threshold_score_0_100: float = 55.0
        self.is_fitted: bool = False
        self.metadata: Dict[str, Any] = {}

    def fit(
        self,
        normal_feature_dicts: List[Dict[str, float]],
        val_normal_feature_dicts: Optional[List[Dict[str, float]]] = None,
        train_run_ids: Optional[List[str]] = None,
        seed: int = 42,
    ) -> None:
        if len(normal_feature_dicts) < 5:
            raise ValueError("Need at least 5 normal training runs to fit Isolation Forest baseline")
        X_train = np.vstack([features_dict_to_vector(d) for d in normal_feature_dicts])
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled)
        self.is_fitted = True

        # Calibrate alert threshold on validation normal runs (95th percentile + margin)
        if val_normal_feature_dicts:
            scores = [self.score(d)["anomaly_score_0_100"] for d in val_normal_feature_dicts]
            self.threshold_score_0_100 = round(float(min(90.0, max(50.0, np.percentile(scores, 95) + 3.0))), 2)
        else:
            scores = [self.score(d)["anomaly_score_0_100"] for d in normal_feature_dicts]
            self.threshold_score_0_100 = round(float(min(90.0, max(50.0, np.percentile(scores, 95) + 5.0))), 2)

        self.metadata = {
            "model_type": "IsolationForest",
            "feature_names": list(FEATURE_NAMES),
            "train_normal_count": len(normal_feature_dicts),
            "train_run_ids": list(train_run_ids or []),
            "threshold_score_0_100": self.threshold_score_0_100,
            "seed": seed,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "score_kind": "heuristic_anomaly_score_not_probability",
        }

    def score(self, feature_dict: Dict[str, float]) -> Dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("ThreeChamberIFBaseline is not fitted")
        x = features_dict_to_vector(feature_dict).reshape(1, -1)
        x_s = self.scaler.transform(x)
        # decision_function > 0 for inliers, < 0 for outliers
        raw_df = float(self.model.decision_function(x_s)[0])
        # Map roughly [-0.3, +0.3] -> [100, 0] clipped
        score_0_100 = float(np.clip(50.0 - raw_df * 160.0, 0.0, 100.0))
        return {
            "anomaly_score_0_100": round(score_0_100, 2),
            "is_anomaly": bool(score_0_100 >= self.threshold_score_0_100),
            "threshold_score_0_100": self.threshold_score_0_100,
            "raw_decision_function": round(raw_df, 4),
            "confidence_kind": "heuristic_anomaly_score_not_probability",
        }

    def save(self, path: str | Path = "models/anomaly_model.joblib") -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "model": self.model,
                "threshold_score_0_100": self.threshold_score_0_100,
                "metadata": self.metadata,
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path = "models/anomaly_model.joblib") -> "ThreeChamberIFBaseline":
        obj = joblib.load(path)
        inst = cls()
        inst.scaler = obj["scaler"]
        inst.model = obj["model"]
        inst.threshold_score_0_100 = float(obj["threshold_score_0_100"])
        inst.metadata = obj.get("metadata", {})
        inst.is_fitted = True
        return inst

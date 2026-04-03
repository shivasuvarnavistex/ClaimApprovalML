"""
Shared model utilities — imported by train_model.py, business_rules.py, and
any inference script.  Placing PlattCalibrator here ensures pickle can
deserialize it regardless of which script loads the .pkl file.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """
    Platt scaling for multi-class XGBoost.
    Fits a LogisticRegression on the base model's raw softmax probabilities
    using a held-out calibration set.  Maps uncalibrated scores to reliable
    probabilities so that the 0.95 confidence threshold is meaningful.
    """
    def __init__(self, base):
        self.base = base
        self.lr   = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        raw = self.base.predict_proba(X)
        self.lr = LogisticRegression(
            max_iter=1000, C=1.0, random_state=42, solver="lbfgs",
        )
        self.lr.fit(raw, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.base.predict_proba(X)
        return self.lr.predict_proba(raw)

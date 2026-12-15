"""Logistic Regression implemented from scratch in NumPy (Stage 10a).

Model:      z = X w + b,   p = sigmoid(z)
Loss (BCE + L2):
    J(w, b) = -(1/N) sum[ y log(p) + (1-y) log(1-p) ] + (lambda/2) ||w||^2
    (bias b is NOT regularized)
Analytic gradients (derived from dJ/dz = (p - y)/N):
    dJ/dw = (1/N) X^T (p - y) + lambda w
    dJ/db = (1/N) sum(p - y)
Optimizer: full-batch gradient descent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid (no overflow for large |z|)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12, sample_weight: np.ndarray | None = None) -> float:
    """Mean binary cross-entropy with probability clipping to avoid log(0)."""
    p = np.clip(p, eps, 1.0 - eps)
    losses = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    if sample_weight is None:
        return float(np.mean(losses))
    return float(np.sum(sample_weight * losses) / np.sum(sample_weight))


@dataclass
class NumpyLogisticRegression:
    learning_rate: float = 0.05
    n_iterations: int = 2000
    l2_lambda: float = 0.01
    epsilon: float = 1e-12
    class_weight: str | None = None  # None or "balanced"
    w: np.ndarray | None = field(default=None, init=False)
    b: float = field(default=0.0, init=False)
    history: dict[str, list[float]] = field(default_factory=dict, init=False)

    def _sample_weights(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight == "balanced":
            n = len(y)
            n_pos = max(1, int(y.sum()))
            n_neg = max(1, n - n_pos)
            w_pos, w_neg = n / (2.0 * n_pos), n / (2.0 * n_neg)
            return np.where(y == 1, w_pos, w_neg)
        return np.ones(len(y))

    def objective(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        p = sigmoid(X @ w + b)
        sw = self._sample_weights(y)
        return bce_loss(y, p, self.epsilon, sw) + 0.5 * self.l2_lambda * float(w @ w)

    def gradients(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
        p = sigmoid(X @ w + b)
        sw = self._sample_weights(y)
        err = sw * (p - y) / np.sum(sw)
        return X.T @ err + self.l2_lambda * w, float(err.sum())

    def gradient_check(self, X: np.ndarray, y: np.ndarray, n_checks: int = 6, h: float = 1e-5, seed: int = 0) -> float:
        """Max relative error between analytic and central-difference gradients."""
        rng = np.random.default_rng(seed)
        w = rng.normal(0, 0.1, X.shape[1])
        b = 0.05
        gw, gb = self.gradients(X, y, w, b)
        errs = []
        for j in rng.choice(X.shape[1], size=min(n_checks, X.shape[1]), replace=False):
            e = np.zeros_like(w)
            e[j] = h
            num = (self.objective(X, y, w + e, b) - self.objective(X, y, w - e, b)) / (2 * h)
            errs.append(abs(num - gw[j]) / max(1e-12, abs(num) + abs(gw[j])))
        num_b = (self.objective(X, y, w, b + h) - self.objective(X, y, w, b - h)) / (2 * h)
        errs.append(abs(num_b - gb) / max(1e-12, abs(num_b) + abs(gb)))
        return float(max(errs))

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> "NumpyLogisticRegression":
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        self.history = {"train_loss": [], "val_loss": []}
        for _ in range(self.n_iterations):
            gw, gb = self.gradients(X, y, self.w, self.b)
            self.w -= self.learning_rate * gw
            self.b -= self.learning_rate * gb
            self.history["train_loss"].append(self.objective(X, y, self.w, self.b))
            if X_val is not None:
                pv = sigmoid(X_val @ self.w + self.b)
                self.history["val_loss"].append(bce_loss(y_val, pv, self.epsilon))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Model not fitted.")
        return sigmoid(np.asarray(X, float) @ self.w + self.b)

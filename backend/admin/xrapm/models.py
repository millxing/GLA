from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class FitResult:
    coefficients: np.ndarray
    intercept: float
    player_index: dict[int, int]
    metadata: dict[str, Any]


@dataclass
class BoxPriorModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        z = np.clip((x - self.mean) / self.scale, -10.0, 10.0)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            pred = z @ self.coefficients + self.intercept
        return np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)


def _weighted_system(x: sparse.csr_matrix, y: np.ndarray, weights: Optional[np.ndarray]) -> tuple[sparse.csr_matrix, np.ndarray]:
    if weights is None:
        return x, y
    w = np.sqrt(np.asarray(weights, dtype=float).clip(min=0.0))
    return x.multiply(w[:, None]).tocsr(), y * w


def fit_penalized_ridge(
    x: sparse.csr_matrix,
    y: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    lambdas: float | np.ndarray = 10000.0,
    prior: Optional[np.ndarray] = None,
) -> np.ndarray:
    if x.shape[0] == 0 or x.shape[1] == 0:
        return np.zeros(x.shape[1], dtype=float)
    y_arr = np.asarray(y, dtype=float)
    prior_arr = np.zeros(x.shape[1], dtype=float) if prior is None else np.asarray(prior, dtype=float)
    if prior_arr.shape[0] != x.shape[1]:
        raise ValueError("prior length must match design matrix columns")

    lambda_arr = np.full(x.shape[1], float(lambdas), dtype=float) if np.isscalar(lambdas) else np.asarray(lambdas, dtype=float)
    if lambda_arr.shape[0] != x.shape[1]:
        raise ValueError("lambdas length must match design matrix columns")

    xw, yw = _weighted_system(x, y_arr, weights)
    penalty = sparse.diags(np.sqrt(lambda_arr.clip(min=0.0)), format="csr")
    augmented_x = sparse.vstack([xw, penalty], format="csr")
    augmented_y = np.concatenate([yw, np.sqrt(lambda_arr.clip(min=0.0)) * prior_arr])
    return np.asarray(lsqr(augmented_x, augmented_y, atol=1e-8, btol=1e-8, iter_lim=2000)[0], dtype=float)


def fit_classic_rapm(
    x: sparse.csr_matrix,
    y: np.ndarray,
    *,
    weights: Optional[np.ndarray],
    player_index: dict[int, int],
    lambda_value: float = 10000.0,
) -> FitResult:
    coefs = fit_penalized_ridge(x, y, weights=weights, lambdas=lambda_value)
    return FitResult(
        coefficients=coefs,
        intercept=0.0,
        player_index=player_index,
        metadata={"model": "classic_rapm", "lambda": lambda_value},
    )


def fit_prior_centered_xrapm(
    x: sparse.csr_matrix,
    y: np.ndarray,
    *,
    weights: Optional[np.ndarray],
    player_index: dict[int, int],
    prior: np.ndarray,
    lambdas: float | np.ndarray = 10000.0,
) -> FitResult:
    coefs = fit_penalized_ridge(x, y, weights=weights, lambdas=lambdas, prior=prior)
    return FitResult(
        coefficients=coefs,
        intercept=0.0,
        player_index=player_index,
        metadata={"model": "xrapm", "lambda": "player_specific" if not np.isscalar(lambdas) else float(lambdas)},
    )


def fit_box_prior_model(features: np.ndarray, target: np.ndarray, *, model_type: str = "ridge") -> Any:
    if model_type == "elastic_net":
        estimator = ElasticNet(alpha=0.05, l1_ratio=0.2, max_iter=20000, random_state=42)
        model = make_pipeline(StandardScaler(), estimator)
        model.fit(features, target)
        return model

    x = np.asarray(features, dtype=float)
    y = np.asarray(target, dtype=float)
    finite = np.isfinite(y) & np.isfinite(x).all(axis=1)
    x = np.nan_to_num(x[finite], nan=0.0, posinf=0.0, neginf=0.0)
    y = y[finite]
    if x.shape[0] == 0:
        return BoxPriorModel(
            mean=np.zeros(features.shape[1], dtype=float),
            scale=np.ones(features.shape[1], dtype=float),
            coefficients=np.zeros(features.shape[1], dtype=float),
            intercept=0.0,
        )
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    z = np.clip((x - mean) / scale, -10.0, 10.0)
    intercept = float(y.mean())
    yc = y - intercept
    alpha = 10.0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        lhs = z.T @ z + alpha * np.eye(z.shape[1])
        rhs = z.T @ yc
    lhs = np.nan_to_num(lhs, nan=0.0, posinf=0.0, neginf=0.0)
    rhs = np.nan_to_num(rhs, nan=0.0, posinf=0.0, neginf=0.0)
    coefficients = np.linalg.solve(lhs, rhs)
    return BoxPriorModel(
        mean=mean,
        scale=scale,
        coefficients=np.asarray(coefficients, dtype=float),
        intercept=intercept,
    )


def player_specific_lambdas(
    minutes: np.ndarray,
    possessions: np.ndarray,
    *,
    base_lambda: float = 10000.0,
    prior_uncertainty: Optional[np.ndarray] = None,
) -> np.ndarray:
    minutes_arr = np.asarray(minutes, dtype=float).clip(min=0.0)
    poss_arr = np.asarray(possessions, dtype=float).clip(min=0.0)
    signal = np.sqrt(np.maximum(poss_arr, minutes_arr * 2.0)).clip(min=1.0)
    uncertainty = np.ones_like(signal) if prior_uncertainty is None else np.asarray(prior_uncertainty, dtype=float).clip(min=0.25)
    return base_lambda * uncertainty * (100.0 / signal)

"""Shared behaviour for scikit-learn style regression models.

:class:`MlModel` is the common base class of every classical machine learning
wrapper (:class:`~dl_trading.models.sklearn_models.RandomForestModel`,
``XGBoostModel``, ``SVMModel``, ``KNNModel``). It factors out:

- regression metric computation (MSE / MAE / R2) for train and validation sets,
- a lightweight history object mimicking ``keras.callbacks.History`` so the
  rest of the code base can treat all models uniformly,
- persistence (``joblib``) and evaluation helpers.

Subclasses only have to implement ``fit``, ``predict`` and ``predict_price``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


class TrainingHistory:
    """Minimal stand-in for ``keras.callbacks.History`` for sklearn models.

    Attributes:
        history: Mapping of metric name to list of per-epoch values. Because
            sklearn estimators train in a single shot, every list has length 1.
    """

    def __init__(self, logs: dict[str, list[float]]) -> None:
        self.history = logs


def regression_logs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    verbose: bool = True,
) -> dict[str, list[float]]:
    """Compute training regression metrics (MSE / MAE / R2).

    Args:
        y_true: Ground truth targets of the training set.
        y_pred: Model predictions on the training set.
        verbose: If True, log the computed metrics at INFO level.

    Returns:
        Dictionary of metric name -> one-element list, compatible with
        :class:`TrainingHistory`.
    """
    train_mse = float(mean_squared_error(y_true, y_pred))
    train_mae = float(mean_absolute_error(y_true, y_pred))
    train_r2 = float(r2_score(y_true, y_pred))

    logs: dict[str, list[float]] = {
        "loss": [train_mse],
        "mse": [train_mse],
        "mae": [train_mae],
        "r2": [train_r2],
    }

    if verbose:
        logger.info(
            "Training MSE: %.6f | MAE: %.6f | R2: %.4f",
            train_mse,
            train_mae,
            train_r2,
        )
    return logs


def validation_logs(
    y_val: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, list[float]]:
    """Compute validation metrics for sklearn style models.

    Args:
        y_val: Ground truth validation targets.
        y_pred: Model predictions on the validation set.

    Returns:
        Dictionary with ``val_loss``, ``val_mse``, ``val_mae`` and ``val_r2``.
    """
    val_mse = float(mean_squared_error(y_val, y_pred))
    return {
        "val_loss": [val_mse],
        "val_mse": [val_mse],
        "val_mae": [float(mean_absolute_error(y_val, y_pred))],
        "val_r2": [float(r2_score(y_val, y_pred))],
    }


class MlModel:
    """Base class for scikit-learn style models used inside strategies.

    Concrete subclasses must define:

    Attributes:
        model: The underlying estimator (e.g. ``RandomForestRegressor``).
        is_fitted: Whether ``fit`` has been called successfully.
        history: A :class:`TrainingHistory` instance or ``None``.
        feature_importances_: Feature importances when the estimator
            exposes them, otherwise ``None``.
    """

    #: Set to True by ``fit``.
    is_fitted: bool = False
    #: Populated by ``fit``.
    history: TrainingHistory | None = None
    #: Populated by ``fit`` when the estimator supports it.
    feature_importances_: np.ndarray | None = None

    def _check_fitted(self, action: str = "make predictions") -> None:
        """Raise if the model has not been fitted yet.

        Args:
            action: Description of the attempted action (for the message).

        Raises:
            ValueError: If the model is not fitted.
        """
        if not self.is_fitted:
            raise ValueError(f"Model must be trained before you can {action}.")

    def _fit_estimator(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None,
        verbose: int,
    ) -> None:
        """Fit ``self.model`` and populate history / feature importances.

        Shared implementation used by every sklearn based wrapper. It performs
        the actual estimator fit, computes train/validation metrics and stores
        them in ``self.history``.

        Args:
            X_train: Training features of shape ``(n_samples, n_features)``.
            y_train: Training targets of shape ``(n_samples,)``.
            validation_data: Optional ``(X_val, y_val)`` tuple.
            verbose: 0 to stay silent, any other value to log metrics.
        """
        if X_train.shape[0] != len(y_train):
            raise ValueError(f"Inconsistent dimensions: X_train {X_train.shape}, y_train {len(y_train)}")

        self.model.fit(X_train, y_train)
        self.is_fitted = True

        if hasattr(self.model, "feature_importances_"):
            self.feature_importances_ = self.model.feature_importances_

        train_pred = self.model.predict(X_train)
        logs = regression_logs(y_train, train_pred, verbose=bool(verbose))
        if validation_data is not None:
            X_val, y_val = validation_data
            logs.update(validation_logs(y_val, self.model.predict(X_val)))
            if verbose:
                logger.info(
                    "Validation MSE: %.6f | MAE: %.6f | R2: %.4f",
                    logs["val_mse"][0],
                    logs["val_mae"][0],
                    logs["val_r2"][0],
                )
        self.history = TrainingHistory(logs)

    # ------------------------------------------------------------------
    # Persistence and evaluation
    # ------------------------------------------------------------------
    def evaluate(self, X: np.ndarray, y: np.ndarray, verbose: int = 1) -> dict[str, float]:
        """Compute MSE / MAE / R2 on the given dataset.

        Args:
            X: Features.
            y: True targets.
            verbose: If non-zero, log the metrics.

        Returns:
            Dictionary with keys ``mse``, ``mae`` and ``r2``.

        Raises:
            ValueError: If the model is not fitted.
        """
        self._check_fitted("be evaluated")
        y_pred = self.predict(X)
        metrics = {
            "mse": float(mean_squared_error(y, y_pred)),
            "mae": float(mean_absolute_error(y, y_pred)),
            "r2": float(r2_score(y, y_pred)),
        }
        if verbose:
            logger.info("MSE: %.6f | MAE: %.6f | R2: %.4f", metrics["mse"], metrics["mae"], metrics["r2"])
        return metrics

    def save_model(self, filepath: str | Path) -> None:
        """Persist the fitted estimator with joblib.

        The file stores a dictionary ``{"model": estimator, "is_fitted": bool}``
        so it can be reloaded by :meth:`load_model`.

        Args:
            filepath: Destination ``.pkl`` path. Parent directories are
                created automatically.

        Raises:
            ValueError: If the model is not fitted.
        """
        self._check_fitted("be saved")
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "is_fitted": self.is_fitted}, filepath)
        logger.info("Model saved: %s", filepath)

    def load_model(self, filepath: str | Path) -> None:
        """Restore an estimator previously written by :meth:`save_model`.

        Args:
            filepath: Path of the ``.pkl`` file.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        filepath = Path(filepath)
        if not filepath.is_file():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        model_data = joblib.load(filepath)
        if isinstance(model_data, dict) and "model" in model_data:
            self.model = model_data["model"]
            self.is_fitted = bool(model_data.get("is_fitted", False))
        else:  # Backwards compatibility with raw estimator dumps.
            self.model = model_data
            self.is_fitted = True
        logger.info("Model loaded: %s", filepath)

    def get_model_info(self) -> dict[str, Any]:
        """Return a short description of the model state.

        Returns:
            Dictionary with fitting status and estimator hyperparameters when
            available.
        """
        if not self.is_fitted:
            return {"status": "not fitted"}

        info: dict[str, Any] = {
            "status": "fitted",
            "estimator": type(self.model).__name__,
            "feature_importance_available": self.feature_importances_ is not None,
        }
        for attribute in ("n_estimators", "max_depth", "learning_rate", "kernel", "n_neighbors"):
            if hasattr(self.model, attribute):
                info[attribute] = getattr(self.model, attribute)
        return info

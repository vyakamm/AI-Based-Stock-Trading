"""Scikit-learn and XGBoost model wrappers.

Every wrapper follows the same contract as the Keras based
:class:`~dl_trading.models.lstm_model.LSTMModel` (``fit`` / ``predict`` /
``predict_price`` / ``save_model``) so strategies can treat all models
uniformly.

The feature vector expected by these models is the flattened version of the
LSTM input: for a window of ``past_history`` days, the features are
``(Open - Adj.Close)`` and ``(High - Low)`` for each day, i.e. a vector of
length ``2 * past_history``. See
:func:`dl_trading.data.preprocessing.prepare_data_for_ml`.
"""

from __future__ import annotations

import numpy as np

from dl_trading.models.base import MlModel


class RandomForestModel(MlModel):
    """Wrapper around ``sklearn.ensemble.RandomForestRegressor``."""

    def __init__(self, n_estimators: int = 100, max_depth: int | None = None, random_state: int = 42) -> None:
        """Create the wrapper.

        Args:
            n_estimators: Number of trees in the forest.
            max_depth: Maximum depth of each tree (``None`` = unlimited).
            random_state: Seed used for reproducibility.
        """
        from sklearn.ensemble import RandomForestRegressor

        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self.history = None
        self.feature_importances_ = None
        self.is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        verbose: int = 1,
        **kwargs,
    ) -> None:
        """Fit the random forest.

        Args:
            X_train: Flattened features, shape ``(n_samples, 2 * past_history)``.
            y_train: Next-day price change targets.
            validation_data: Optional ``(X_val, y_val)`` tuple for metrics.
            verbose: 0 to stay silent.
            **kwargs: Ignored, kept for API compatibility with Keras.
        """
        self._fit_estimator(X_train, y_train, validation_data, verbose)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict targets for multiple samples.

        Args:
            X: Feature matrix.

        Returns:
            Array of predictions.

        Raises:
            ValueError: If the model is not fitted.
        """
        self._check_fitted("make predictions")
        return self.model.predict(X)

    def predict_price(self, input_data: np.ndarray) -> float:
        """Predict the next-day price change for a single sample.

        Args:
            input_data: Flattened feature vector of shape ``(1, n_features)``.

        Returns:
            Scalar prediction.
        """
        input_array = np.asarray(input_data)
        if input_array.ndim == 1:
            input_array = input_array.reshape(1, -1)
        return float(self.predict(input_array)[0])


class XGBoostModel(MlModel):
    """Wrapper around ``xgboost.XGBRegressor``.

    XGBoost is imported lazily so the package stays usable without it.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ) -> None:
        """Create the wrapper.

        Args:
            n_estimators: Number of boosting rounds.
            max_depth: Maximum tree depth.
            learning_rate: Boosting learning rate.
            random_state: Seed used for reproducibility.

        Raises:
            ImportError: If the ``xgboost`` package is not installed.
        """
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "xgboost is required for XGBoostModel. "
                "Install it with: pip install 'dl-stock-trading-strategy[xgboost]'"
            ) from exc

        self.model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1,
        )
        self.history = None
        self.feature_importances_ = None
        self.is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        verbose: int = 1,
        **kwargs,
    ) -> None:
        """Fit the gradient boosted ensemble (see RandomForestModel.fit)."""
        self._fit_estimator(X_train, y_train, validation_data, verbose)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict targets for multiple samples."""
        self._check_fitted("make predictions")
        return self.model.predict(X)

    def predict_price(self, input_data: np.ndarray) -> float:
        """Predict the next-day price change for a single sample."""
        input_array = np.asarray(input_data)
        if input_array.ndim == 1:
            input_array = input_array.reshape(1, -1)
        return float(self.predict(input_array)[0])


class SVMModel(MlModel):
    """Wrapper around ``sklearn.svm.SVR``."""

    def __init__(self, kernel: str = "rbf", C: float = 1.0, gamma: str = "scale") -> None:
        """Create the wrapper.

        Args:
            kernel: SVM kernel type (``linear``, ``rbf``, ``poly``...).
            C: Regularization strength.
            gamma: Kernel coefficient.
        """
        from sklearn.svm import SVR

        self.model = SVR(kernel=kernel, C=C, gamma=gamma)
        self.history = None
        self.feature_importances_ = None
        self.is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        verbose: int = 1,
        **kwargs,
    ) -> None:
        """Fit the support vector regressor (see RandomForestModel.fit)."""
        self._fit_estimator(X_train, y_train, validation_data, verbose)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict targets for multiple samples."""
        self._check_fitted("make predictions")
        return self.model.predict(X)

    def predict_price(self, input_data: np.ndarray) -> float:
        """Predict the next-day price change for a single sample."""
        input_array = np.asarray(input_data)
        if input_array.ndim == 1:
            input_array = input_array.reshape(1, -1)
        return float(self.predict(input_array)[0])


class KNNModel(MlModel):
    """Wrapper around ``sklearn.neighbors.KNeighborsRegressor``."""

    def __init__(self, n_neighbors: int = 5, weights: str = "uniform") -> None:
        """Create the wrapper.

        Args:
            n_neighbors: Number of neighbors used for the regression.
            weights: Weighting scheme (``uniform`` or ``distance``).
        """
        from sklearn.neighbors import KNeighborsRegressor

        self.model = KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights, n_jobs=-1)
        self.history = None
        self.feature_importances_ = None
        self.is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        verbose: int = 1,
        **kwargs,
    ) -> None:
        """Fit the k-nearest-neighbors regressor (see RandomForestModel.fit)."""
        self._fit_estimator(X_train, y_train, validation_data, verbose)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict targets for multiple samples."""
        self._check_fitted("make predictions")
        return self.model.predict(X)

    def predict_price(self, input_data: np.ndarray) -> float:
        """Predict the next-day price change for a single sample."""
        input_array = np.asarray(input_data)
        if input_array.ndim == 1:
            input_array = input_array.reshape(1, -1)
        return float(self.predict(input_array)[0])

    def find_optimal_k(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        k_range: range = range(1, 21),
    ) -> int:
        """Grid-search the number of neighbors by validation MSE.

        Args:
            X_train: Training features.
            y_train: Training targets.
            X_val: Validation features.
            y_val: Validation targets.
            k_range: Candidate values of ``k``.

        Returns:
            The value of ``k`` with the lowest validation MSE.
        """
        from sklearn.metrics import mean_squared_error
        from sklearn.neighbors import KNeighborsRegressor

        best_k, best_score = 1, float("inf")
        for k in k_range:
            candidate = KNeighborsRegressor(n_neighbors=k, n_jobs=-1)
            candidate.fit(X_train, y_train)
            score = mean_squared_error(y_val, candidate.predict(X_val))
            if score < best_score:
                best_k, best_score = k, score
        return best_k

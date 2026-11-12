"""Model wrappers for trading signal prediction.

The scikit-learn style wrappers (RandomForest, XGBoost, SVM, KNN) are
importable eagerly. The TensorFlow/Keras based :class:`LSTMModel` is exposed
lazily so that importing ``dl_trading.models`` does not pay the TensorFlow
import cost unless an LSTM is actually used.
"""

from typing import Any

from dl_trading.models.base import MlModel
from dl_trading.models.sklearn_models import (
    KNNModel,
    RandomForestModel,
    SVMModel,
    XGBoostModel,
)

__all__ = [
    "KNNModel",
    "LSTMModel",
    "MlModel",
    "RandomForestModel",
    "SVMModel",
    "XGBoostModel",
]


def __getattr__(name: str) -> Any:
    """Lazily import :class:`LSTMModel` (and therefore TensorFlow) on demand."""
    if name == "LSTMModel":
        from dl_trading.models.lstm_model import LSTMModel

        return LSTMModel
    raise AttributeError(f"module 'dl_trading.models' has no attribute '{name}'")

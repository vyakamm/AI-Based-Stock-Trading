"""TensorFlow / Keras LSTM model for next-day price change prediction.

The network reads a window of ``past_history`` days encoded as **two feature
channels** (timesteps):

1. ``Open - Adj.Close``: overnight volatility proxy,
2. ``High - Low``: intraday range,

and predicts the **next-day change of ``Adj.Close``** (a signed value: positive
means the strategy should consider a long position). The Keras input shape is
therefore ``(2, past_history)``.

The architecture is a stacked LSTM with dropout followed by a ``Dense(1)``
head, compiled with Adam and MSE loss.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

try:  # TensorFlow is an optional dependency; give an actionable error.
    import tensorflow as tf
except ImportError as _exc:  # pragma: no cover - depends on env
    tf = None
    _TENSORFLOW_IMPORT_ERROR = _exc


def _require_tensorflow() -> tf:
    """Return the TensorFlow module or raise an actionable ImportError."""
    if tf is None:  # pragma: no cover - depends on env
        raise ImportError(
            "TensorFlow is required for LSTM models. Install it with: "
            "pip install 'dl-stock-trading-strategy[tensorflow-cpu]' "
            "(or [tensorflow] for GPU support)."
        ) from _TENSORFLOW_IMPORT_ERROR
    return tf


class LSTMModel:
    """Stacked LSTM regressor predicting the next-day ``Adj.Close`` change."""

    def __init__(
        self,
        input_shape: tuple[int, int],
        lstm_layer_units: int,
        stack_depth: int,
        dropout: float = 0.5,
        recurrent_dropout: float = 0.5,
    ) -> None:
        """Build and compile the stacked LSTM.

        Args:
            input_shape: Keras input shape ``(2, past_history)``.
            lstm_layer_units: Number of units in every LSTM layer.
            stack_depth: Number of stacked LSTM layers (>= 1).
            dropout: Dropout rate inside each LSTM layer.
            recurrent_dropout: Recurrent dropout rate inside each LSTM layer.
        """
        tf_module = _require_tensorflow()
        keras = tf_module.keras
        LSTM = keras.layers.LSTM
        Dense = keras.layers.Dense

        if stack_depth < 1:
            raise ValueError(f"stack_depth must be >= 1, got {stack_depth}")

        layers = [keras.Input(shape=input_shape, name="features")]
        for layer_index in range(stack_depth):
            return_sequences = layer_index < stack_depth - 1
            layers.append(
                LSTM(
                    units=lstm_layer_units,
                    dropout=dropout,
                    recurrent_dropout=recurrent_dropout,
                    return_sequences=return_sequences,
                )
            )
        layers.append(Dense(1))
        self.model = keras.Sequential(layers, name="stacked_lstm")
        self.model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mse"])
        self.history: tf.keras.callbacks.History | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 20,
        batch_size: int = 32,
        verbose: int = 1,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        early_stopping: bool = True,
        patience: int = 10,
        **kwargs,
    ) -> None:
        """Train the network.

        Args:
            X_train: Sequences of shape ``(n_samples, 2, past_history)``.
            y_train: Next-day price change targets, shape ``(n_samples,)``.
            epochs: Maximum number of training epochs.
            batch_size: Mini-batch size.
            verbose: Keras verbosity (0 = silent, 1 = progress bar).
            validation_data: Optional ``(X_val, y_val)`` tuple.
            early_stopping: Enable early stopping on ``val_loss`` (requires
                ``validation_data``).
            patience: Early stopping patience in epochs.
            **kwargs: Forwarded to ``keras.Model.fit``.
        """
        callbacks = []
        if early_stopping and validation_data is not None:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
            )
        self.history = self.model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            verbose=verbose,
            callbacks=callbacks,
            **kwargs,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict targets for a batch of sequences.

        Args:
            X: Array of shape ``(n_samples, 2, past_history)``.

        Returns:
            Array of predictions with shape ``(n_samples, 1)``.
        """
        return self.model.predict(X, verbose=0)

    def predict_price(self, input_data: np.ndarray) -> float:
        """Predict the next-day price change for a single window.

        Args:
            input_data: Array of shape ``(2, past_history)``: two feature
                channels over ``past_history`` days.

        Returns:
            Scalar prediction.
        """
        prediction = self.model.predict(np.asarray([input_data]), verbose=0)
        return float(prediction[0][0])

    def save_model(self, filepath: str | Path) -> None:
        """Save the Keras model in H5 format.

        Args:
            filepath: Destination ``.h5`` path. Parent directories are created
                automatically.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(filepath)
        logger.info("LSTM model saved: %s", filepath)

    def _load_legacy_h5(self, filepath: Path) -> object:
        """Load an H5 file saved by Keras 3.6 with a legacy initializer name.

        Keras 3.6 serialized ``Orthogonal`` as ``OrthogonalInitializer``.  Newer
        Keras releases refuse to deserialize that class name.  The weights are
        unaffected, so a temporary copy of the H5 file is patched to the modern
        name and loaded normally; the original artifact is left untouched.
        """
        import json
        import shutil
        import tempfile

        import h5py

        temporary_dir = Path(tempfile.mkdtemp(prefix="dl_trading_lstm_"))
        temporary_path = temporary_dir / "model.h5"
        try:
            shutil.copyfile(filepath, temporary_path)
            with h5py.File(temporary_path, "r+") as handle:
                raw_config = handle.attrs.get("model_config")
                if raw_config is None:
                    raise ValueError(f"Missing model_config in {filepath}")

                config = json.loads(raw_config)

                def patch(node: object) -> None:
                    if isinstance(node, dict):
                        if node.get("class_name") == "OrthogonalInitializer":
                            node["class_name"] = "Orthogonal"
                        for value in node.values():
                            patch(value)
                    elif isinstance(node, list):
                        for value in node:
                            patch(value)

                patch(config)
                handle.attrs["model_config"] = json.dumps(config)

            return tf.keras.models.load_model(temporary_path)
        finally:
            shutil.rmtree(temporary_dir, ignore_errors=True)

    def load_model(self, filepath: str | Path) -> None:
        """Replace the internal Keras model with one loaded from disk.

        Args:
            filepath: Path to a ``.h5`` file produced by :meth:`save_model`.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        filepath = Path(filepath)
        if not filepath.is_file():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        try:
            self.model = tf.keras.models.load_model(filepath)
        except ValueError as error:
            if "OrthogonalInitializer" not in str(error):
                raise
            logger.warning(
                "Legacy Keras initializer detected in %s; retrying with a patched temporary copy.",
                filepath,
            )
            self.model = self._load_legacy_h5(filepath)
        logger.info("LSTM model loaded: %s", filepath)

    def plot_training_history(self, save_path: str | Path | None = None) -> None:
        """Plot (and optionally save) the loss and MSE curves.

        Args:
            save_path: If given, the figure is written to this path instead of
                being shown interactively.
        """
        import matplotlib.pyplot as plt

        if self.history is None:
            logger.warning("No training history available. Train the model first.")
            return

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(self.history.history["loss"], label="Training loss")
        if "val_loss" in self.history.history:
            plt.plot(self.history.history["val_loss"], label="Validation loss")
        plt.title("Model loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE loss")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(self.history.history["mse"], label="Training MSE")
        if "val_mse" in self.history.history:
            plt.plot(self.history.history["val_mse"], label="Validation MSE")
        plt.title("Model MSE")
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.legend()

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Training history plot saved to %s", save_path)
            plt.close()
        else:
            plt.show()

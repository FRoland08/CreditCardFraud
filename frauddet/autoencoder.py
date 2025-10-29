# frauddet/autoencoder.py
import numpy as np
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError as e:
    raise ImportError("TensorFlow is required for the autoencoder. Install it with `pip install tensorflow`.") from e


def autoencoder_train(X_train: np.ndarray, encoding_dim: int = 16, epochs: int = 20, batch_size: int = 256):
    """Train a simple dense autoencoder on the training data."""
    input_dim = X_train.shape[1]

    # Define encoder-decoder
    input_layer = keras.Input(shape=(input_dim,))
    encoded = layers.Dense(encoding_dim, activation="relu")(input_layer)
    decoded = layers.Dense(input_dim, activation="sigmoid")(encoded)
    autoencoder = keras.Model(input_layer, decoded)

    autoencoder.compile(optimizer="adam", loss="mse")
    history = autoencoder.fit(
        X_train, X_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=1
    )
    return autoencoder, history


def autoencoder_scores(autoencoder, X_test: np.ndarray) -> np.ndarray:
    """Compute reconstruction error (MSE) as anomaly score."""
    reconstructions = autoencoder.predict(X_test, verbose=0)
    errors = np.mean(np.square(X_test - reconstructions), axis=1)
    return errors


# -------------------------
# Supervised Autoencoder (SAE)
# -------------------------

def supervised_autoencoder_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    encoding_dim: int = 16,
    epochs: int = 20,
    batch_size: int = 256,
    alpha: float = 1.0,   # weight for reconstruction loss
    beta: float = 1.0,    # weight for classification loss
    dropout: float = 0.0,
    class_weight: dict | None = None,  # e.g., {0: w0, 1: w1}
):
    """
    Train a supervised autoencoder (multi-task):
      Loss = alpha * MSE(X, X_hat) + beta * BCE(y, y_hat)
    Uses per-output sample_weight (lists) to emulate class weighting on the classification head.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    input_dim = X_train.shape[1]
    y_train = y_train.astype(np.float32).reshape(-1, 1)
    n = X_train.shape[0]

    # ----- Model -----
    inputs = keras.Input(shape=(input_dim,), name="inputs")
    z = layers.Dense(encoding_dim, activation="relu", name="latent")(inputs)
    z_cls = layers.Dropout(dropout, name="cls_dropout")(z) if dropout and dropout > 0 else z

    recon = layers.Dense(input_dim, activation="sigmoid", name="reconstruction")(z)
    cls = layers.Dense(1, activation="sigmoid", name="classification")(z_cls)

    model = keras.Model(inputs=inputs, outputs=[recon, cls], name="supervised_autoencoder")

    # Compile using LISTS (order = [reconstruction, classification])
    model.compile(
        optimizer="adam",
        loss=["mse", "binary_crossentropy"],
        loss_weights=[alpha, beta],
        metrics=[[], [keras.metrics.AUC(name="auc"),
                      keras.metrics.Precision(name="precision"),
                      keras.metrics.Recall(name="recall")]],
    )

    # ----- per-output sample weights as LISTS -----
    sw_recon = np.ones((n,), dtype=np.float32)  # equal weighting for reconstruction
    if class_weight is not None:
        w0 = float(class_weight.get(0, 1.0))
        w1 = float(class_weight.get(1, 1.0))
        sw_cls = np.where(y_train.squeeze() > 0.5, w1, w0).astype(np.float32)
    else:
        sw_cls = np.ones((n,), dtype=np.float32)

    history = model.fit(
        X_train,
        [X_train, y_train],                 # targets as LIST in same order as outputs
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=1,
        sample_weight=[sw_recon, sw_cls],   # weights as LIST in same order as outputs
    )
    return model, history


def supervised_autoencoder_scores(model, X: np.ndarray) -> np.ndarray:
    """
    Use the classifier head probabilities as anomaly scores (higher = more likely fraud).
    """
    # model outputs: [reconstruction, classification]
    _, proba = model.predict(X, verbose=0)
    proba = np.squeeze(proba, axis=-1)
    return proba

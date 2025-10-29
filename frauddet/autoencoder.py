# frauddet/autoencoder.py
# - Autoencoder learns to rebuild inputs; bad recon = sus.
# - Supervised AE does that + predicts labels, so the latent is useful for fraud too.

import numpy as np
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError as e:
    raise ImportError("You need TensorFlow for the autoencoder. Install with pip install tensorflow ") from e


# ───────── Unsupervised Autoencoder ─────────
def autoencoder_train(
    X_train: np.ndarray,
    encoding_dim: int = 16,
    epochs: int = 20,
    batch_size: int = 256,
):
    # Bottleneck forces the net to keep only the important patterns
    input_dim = X_train.shape[1]
    inputs = keras.Input(shape=(input_dim,))
    z = layers.Dense(encoding_dim, activation="relu")(inputs)
    x_hat = layers.Dense(input_dim, activation="sigmoid")(z)
    autoencoder = keras.Model(inputs, x_hat)

    # MSE = how close was the rebuild of each feature
    autoencoder.compile(optimizer="adam", loss="mse")

    # Train X X  shuffle to mix batches
    history = autoencoder.fit(
        X_train, X_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=1,
    )
    return autoencoder, history


def autoencoder_scores(autoencoder, X_test: np.ndarray) -> np.ndarray:
    # Bigger reconstruction error = sus
    recon = autoencoder.predict(X_test, verbose=0)
    return np.mean(np.square(X_test - recon), axis=1)


# ───────── Supervised Autoencoder (reconstruction + classification) ─────────
def supervised_autoencoder_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    encoding_dim: int = 16,
    epochs: int = 20,
    batch_size: int = 256,
    alpha: float = 1.0,          # weight for reconstruction
    beta: float = 1.0,           # weight for classification
    dropout: float = 0.0, 
    class_weight: dict | None = None,  # used for rare positives I think
):
    # compressed latent that both reconstructs inputs and separates frauds
    input_dim = X_train.shape[1]
    y_train = y_train.astype(np.float32).reshape(-1, 1)
    n = X_train.shape[0]

    inputs = keras.Input(shape=(input_dim,), name="inputs")
    z = layers.Dense(encoding_dim, activation="relu", name="latent")(inputs)

    # CHATGPT said it needs to dropout here only on the classifier path to avoid memorizing noise (i dont really understand this)
    z_cls = layers.Dropout(dropout, name="cls_dropout")(z) if dropout and dropout > 0 else z

    # one of these rebuilds, and the other one predicts
    recon = layers.Dense(input_dim, activation="sigmoid", name="reconstruction")(z)
    cls = layers.Dense(1, activation="sigmoid", name="classification")(z_cls)

    model = keras.Model(inputs=inputs, outputs=[recon, cls], name="supervised_autoencoder")

    model.compile(
        optimizer="adam",
        loss=["mse", "binary_crossentropy"],
        loss_weights=[alpha, beta],
        metrics=[[], [keras.metrics.AUC(name="auc"),
                      keras.metrics.Precision(name="precision"),
                      keras.metrics.Recall(name="recall")]],
    )

    # Chatgpt said that class reweighting via per-sample weights is good so that the rare positives matter more
    sw_recon = np.ones((n,), dtype=np.float32)
    if class_weight is not None:
        w0 = float(class_weight.get(0, 1.0))
        w1 = float(class_weight.get(1, 1.0))
        sw_cls = np.where(y_train.squeeze() > 0.5, w1, w0).astype(np.float32)
    else:
        sw_cls = np.ones((n,), dtype=np.float32)

    history = model.fit(
        X_train,
        [X_train, y_train],
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=1,
        sample_weight=[sw_recon, sw_cls],
    )
    return model, history


def supervised_autoencoder_scores(model, X: np.ndarray) -> np.ndarray:
    _, proba = model.predict(X, verbose=0)
    return np.squeeze(proba, axis=-1)

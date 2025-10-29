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
    autoencoder.fit(
        X_train, X_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=1
    )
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

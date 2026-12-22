from ..domain.feature_spec import DIM, STEPS


def build_model(classes):
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input((STEPS, DIM)),
            tf.keras.layers.LSTM(64),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

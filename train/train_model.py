import tensorflow as tf
from data_loader import get_data_loaders
from configs import EPOCHS, MODEL_SAVE_PATH

def build_cnn():
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=(224,224,3)),
        tf.keras.layers.MaxPool2D(),
        
        tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
        tf.keras.layers.MaxPool2D(),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )

    return model

def train():
    train_data, val_data = get_data_loaders()
    model = build_cnn()

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        MODEL_SAVE_PATH,
        save_best_only=True,
        monitor="val_loss"
    )

    model.fit(
        train_data,
        epochs=EPOCHS,
        validation_data=val_data,
        callbacks=[checkpoint]
    )

    print("Training completed! Best model saved.")

if __name__ == "__main__":
    train()


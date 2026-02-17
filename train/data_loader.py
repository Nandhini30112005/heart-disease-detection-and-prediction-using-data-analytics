from tensorflow.keras.preprocessing.image import ImageDataGenerator
from configs import IMAGE_SIZE, BATCH_SIZE, TRAIN_DIR, VAL_DIR

def get_data_loaders():
    train_gen = ImageDataGenerator(rescale=1/255.0)
    val_gen = ImageDataGenerator(rescale=1/255.0)

    train_data = train_gen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary"
    )

    val_data = val_gen.flow_from_directory(
        VAL_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary"
    )

    return train_data, val_data


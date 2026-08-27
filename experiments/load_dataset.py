

import tensorflow as tf

data_path = "data/EuroSAT_RGB"

train_dataset = tf.keras.utils.image_dataset_from_directory(
    data_path,
    image_size=(64, 64),
    batch_size=32,
    validation_split=0.2,
    subset="training",
    seed=123
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    data_path,
    image_size=(64, 64),
    batch_size=32,
    validation_split=0.2,
    subset="validation",
    seed=123
)
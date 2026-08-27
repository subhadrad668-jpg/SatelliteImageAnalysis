import tensorflow as tf

# -----------------------------
# 1. Settings
# -----------------------------

data_path = "data/EuroSAT_RGB"

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32
NUM_CLASSES = 10
SEED = 123


# -----------------------------
# 2. Load 80% training data
# -----------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    data_path,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=SEED
)


# -----------------------------
# 3. Load remaining 20%
# -----------------------------

remaining_dataset = tf.keras.utils.image_dataset_from_directory(
    data_path,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=SEED
)


# -----------------------------
# 4. Split remaining 20%
#    into 10% validation
#    and 10% test
# -----------------------------

validation_batches = len(remaining_dataset) // 2

validation_dataset = remaining_dataset.take(validation_batches)
test_dataset = remaining_dataset.skip(validation_batches)


# -----------------------------
# 5. Get class names
# -----------------------------

class_names = train_dataset.class_names

print("Classes:")
print(class_names)

print("Training batches:", len(train_dataset))
print("Validation batches:", len(validation_dataset))
print("Test batches:", len(test_dataset))


# -----------------------------
# 6. Improve data pipeline
# -----------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.cache().shuffle(1000).prefetch(
    buffer_size=AUTOTUNE
)

validation_dataset = validation_dataset.cache().prefetch(
    buffer_size=AUTOTUNE
)

test_dataset = test_dataset.cache().prefetch(
    buffer_size=AUTOTUNE
)


# -----------------------------
# 7. Build CNN
# -----------------------------

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 3)),

    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
])


# -----------------------------
# 8. Compile model
# -----------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)




# -----------------------------
# 9. Train model
# -----------------------------


history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)

# -----------------------------
# 10. Evaluate on test data
# -----------------------------

test_loss, test_accuracy = model.evaluate(test_dataset)

print("Test accuracy:", test_accuracy)
print("Test loss:", test_loss)


# -----------------------------
# 11. Save trained model
# -----------------------------

model.save("models/eurosat_cnn_baseline.keras")

print("Model saved successfully!")
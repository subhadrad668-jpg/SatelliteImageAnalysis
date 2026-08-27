import tensorflow as tf

# -----------------------------
# 1. Settings
# -----------------------------

data_path = "data/EuroSAT_RGB"

IMAGE_SIZE = (96, 96)
BATCH_SIZE = 32
NUM_CLASSES = 10
SEED = 123


# -----------------------------
# 2. Load training data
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
# 3. Load validation + test data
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
# -----------------------------

validation_batches = len(remaining_dataset) // 2

validation_dataset = remaining_dataset.take(validation_batches)
test_dataset = remaining_dataset.skip(validation_batches)


# -----------------------------
# 5. Data pipeline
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
# 6. Load pretrained MobileNetV2
# -----------------------------

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,
    weights="imagenet"
)


# -----------------------------
# 7. Freeze the entire model first
# -----------------------------

base_model.trainable = False


# -----------------------------
# 8. Build classification model
# -----------------------------

model = tf.keras.Sequential([
    base_model,

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
])


# -----------------------------
# 9. First compile
# -----------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# -----------------------------
# 10. Train classification head
# -----------------------------

print("\nTraining classification head...\n")

model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=5
)


# -----------------------------
# 11. Unfreeze MobileNetV2
# -----------------------------

base_model.trainable = True


# Freeze earlier layers
for layer in base_model.layers[:-30]:
    layer.trainable = False


# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False


# -----------------------------
# 12. Recompile with small
#     learning rate
# -----------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# -----------------------------
# 13. Fine-tune
# -----------------------------

print("\nFine-tuning MobileNetV2...\n")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)


# -----------------------------
# 14. Evaluate
# -----------------------------

test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nFine-tuned MobileNetV2")
print("Test accuracy:", test_accuracy)
print("Test loss:", test_loss)


# -----------------------------
# 15. Save model
# -----------------------------

model.save("models/eurosat_mobilenetv2_finetuned.keras")

print("Fine-tuned model saved successfully!")
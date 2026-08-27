import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


# -----------------------------
# 1. Settings
# -----------------------------

data_path = "data/EuroSAT_RGB"

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32
SEED = 123


# -----------------------------
# 2. Load saved baseline model
# -----------------------------

model = tf.keras.models.load_model(
    "models/eurosat_cnn_baseline.keras"
)

print("Model loaded successfully!")


# -----------------------------
# 3. Load training dataset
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
# 4. Load remaining data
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
# 5. Recreate validation/test split
# -----------------------------

validation_batches = len(remaining_dataset) // 2

validation_dataset = remaining_dataset.take(validation_batches)
test_dataset = remaining_dataset.skip(validation_batches)


# -----------------------------
# 6. Class names
# -----------------------------

class_names = train_dataset.class_names

print("\nClasses:")
print(class_names)


# -----------------------------
# 7. Evaluate model
# -----------------------------

test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nTest Accuracy:", test_accuracy)
print("Test Loss:", test_loss)


# -----------------------------
# 8. Generate predictions
# -----------------------------

y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)


y_true = np.array(y_true)
y_pred = np.array(y_pred)

print("\nPredictions generated!")


# -----------------------------
# 9. Classification report
# -----------------------------

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names
    )
)


# -----------------------------
# 10. Confusion matrix
# -----------------------------

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("EuroSAT Confusion Matrix")

plt.tight_layout()
plt.show()

# -----------------------------
# 11. Show sample predictions
# -----------------------------

# Take one batch from test dataset
for images, labels in test_dataset.take(1):

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    confidence_scores = np.max(predictions, axis=1)

    plt.figure(figsize=(12, 10))

    for i in range(12):

        plt.subplot(3, 4, i + 1)

        # Display image
        plt.imshow(images[i].numpy().astype("uint8"))

        actual = class_names[labels[i].numpy()]
        predicted = class_names[predicted_classes[i]]
        confidence = confidence_scores[i] * 100

        plt.title(
            f"Actual: {actual}\n"
            f"Predicted: {predicted}\n"
            f"Confidence: {confidence:.1f}%"
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()
    # -----------------------------
# 12. Find low-confidence predictions
# -----------------------------

all_images = []
all_labels = []
all_predictions = []
all_confidences = []

for images, labels in test_dataset:

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    confidence_scores = np.max(predictions, axis=1)

    all_images.extend(images.numpy())
    all_labels.extend(labels.numpy())
    all_predictions.extend(predicted_classes)
    all_confidences.extend(confidence_scores)


all_images = np.array(all_images)
all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)
all_confidences = np.array(all_confidences)


# Find lowest confidence predictions
lowest_indices = np.argsort(all_confidences)[:12]


plt.figure(figsize=(12, 10))

for i, index in enumerate(lowest_indices):

    plt.subplot(3, 4, i + 1)

    plt.imshow(
        all_images[index].astype("uint8")
    )

    actual = class_names[all_labels[index]]
    predicted = class_names[all_predictions[index]]
    confidence = all_confidences[index] * 100

    plt.title(
        f"Actual: {actual}\n"
        f"Predicted: {predicted}\n"
        f"Confidence: {confidence:.1f}%"
    )

    plt.axis("off")


plt.tight_layout()
plt.show()
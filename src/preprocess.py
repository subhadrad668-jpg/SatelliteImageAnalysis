import cv2
import numpy as np

IMG_SIZE = (224, 224)

def preprocess_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # OpenCV loads BGR, while the model expects RGB.
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize to MobileNetV2 input size.
    image = cv2.resize(image, IMG_SIZE)

    image = image.astype(np.float32)

    # Scale pixels from [0,255] to [-1,1].
    image = (image / 127.5) - 1.0

    return image

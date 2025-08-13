# demo.py
import tensorflow as tf
import numpy as np
import cv2
from scripts.preprocessing import CLASS_NAMES

model = tf.keras.models.load_model("../models/transfer_model_mobilenetv2.h5")

def predict_image(image_path):
    img = cv2.imread(image_path)
    img_resized = cv2.resize(img, (96,96)) / 255.0
    pred = model.predict(np.expand_dims(img_resized, axis=0))
    label = CLASS_NAMES[np.argmax(pred)]
    print(f"Predicted: {label}")

if __name__ == "__main__":
    predict_image("test_image.jpg")

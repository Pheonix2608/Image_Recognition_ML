# data_augmentation.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from preprocessing import load_and_preprocess_data, CLASS_NAMES

(x_train, y_train), (x_test, y_test) = load_and_preprocess_data()

datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
datagen.fit(x_train)

model = tf.keras.models.load_model("../models/basic_cnn_model.h5")

history = model.fit(datagen.flow(x_train, y_train, batch_size=64),
                    epochs=10, validation_data=(x_test, y_test))

# Predictions
y_pred = np.argmax(model.predict(x_test), axis=1)
y_true = y_test.flatten()

print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix - Augmented CNN")
plt.savefig("../visualizations/confusion_matrix.png")
plt.show()

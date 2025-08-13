# preprocessing.py
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# CIFAR-10 class labels
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

def load_and_preprocess_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    return (x_train, y_train), (x_test, y_test)

def visualize_samples(x, y, num=10):
    plt.figure(figsize=(10, 5))
    for i in range(num):
        plt.subplot(2, 5, i+1)
        plt.imshow(x[i])
        plt.title(CLASS_NAMES[y[i][0]])
        plt.axis('off')
    plt.show()

if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    visualize_samples(x_train, y_train)

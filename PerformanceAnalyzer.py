import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import cv2
import os
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

class PerformanceAnalyzer:
    def __init__(self, model: object, history: object) -> object:
        self.model = model
        self.history = history

    def plot_training_history(self):
        """
        Plot training and validation metrics
        """
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()

        plt.tight_layout()
        plt.show()

    def generate_confusion_matrix(self, test_data, test_labels):
        """
        Generate and plot confusion matrix
        """
        # Predict on test data
        predictions = self.model.predict(test_data)
        predicted_classes = np.argmax(predictions, axis=1)  # Get class indices of predictions
        true_classes = np.argmax(test_labels, axis=1)  # Get class indices of true labels

        # Compute confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)

        # Display confusion matrix
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.show()


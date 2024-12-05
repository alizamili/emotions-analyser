import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import cv2
import os
from datetime import datetime


class ModelTrainer:
    def __init__(self, model, log_dir="logs"):
        self.model = model
        self.log_dir = log_dir
        self.setup_tensorboard()

    def setup_tensorboard(self):
        """
        Configure TensorBoard logging
        """
        current_time = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.train_log_dir = os.path.join(self.log_dir, current_time, 'train')
        self.tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=self.train_log_dir, histogram_freq=1)

    def train(self, train_data, valid_data, epochs=50):
        """
        Train the model with logging and checkpointing
        """
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            "best_model.h5", monitor='val_accuracy', save_best_only=True, verbose=1
        )
        early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

        self.history = self.model.fit(
            train_data,
            validation_data=valid_data,
            epochs=epochs,
            batch_size=64,
            callbacks=[self.tensorboard_callback, checkpoint_callback, early_stopping, reduce_lr]
        )

    def evaluate(self, test_data):
        """
        Evaluate model performance
        """
        results = self.model.evaluate(test_data)
        metrics = {
            'test_loss': results[0],
            'test_accuracy': results[1]
        }
        return metrics


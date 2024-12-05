import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import cv2
import os
from datetime import datetime


# 3. Training and Evaluation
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
        self.test_log_dir = os.path.join(self.log_dir, current_time, 'test')
        self.train_summary_writer = tf.summary.create_file_writer(self.train_log_dir)
        self.test_summary_writer = tf.summary.create_file_writer(self.test_log_dir)

    def train(self, train_data, valid_data, epochs=50):
        """
        Train the model with logging and checkpointing
        """
        checkpoint_path = "checkpoints/cp-{epoch:04d}.ckpt"
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, save_weights_only=True, verbose=1, period=5)

        tensorboard_callback = tf.keras.callbacks.TensorBoard(
            log_dir=self.log_dir, histogram_freq=1)

        self.history = self.model.fit(
            train_data,
            validation_data=valid_data,
            epochs=epochs,
            callbacks=[checkpoint_callback, tensorboard_callback]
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





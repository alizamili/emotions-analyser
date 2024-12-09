import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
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
        self.test_log_dir = os.path.join(self.log_dir, current_time, 'test')
        self.train_summary_writer = tf.summary.create_file_writer(self.train_log_dir)
        self.test_summary_writer = tf.summary.create_file_writer(self.test_log_dir)

    def train(self, train_data, valid_data, epochs=50):
        """
        Train the model with logging and checkpointing
        """
        # Create tensorboard callback
        tensorboard_callback = tf.keras.callbacks.TensorBoard(
            log_dir=self.log_dir, histogram_freq=1)

        # Modified checkpoint callback to save in TensorFlow format
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            "best_model/weights",  # Change path to directory
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=True,  # Only save weights
            verbose=1
        )

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True
        )

        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            verbose=1
        )

        train_images, train_labels = train_data

        self.history = self.model.fit(
            train_images, train_labels,
            validation_data=valid_data,
            epochs=epochs,
            batch_size=64,
            callbacks=[tensorboard_callback, checkpoint_callback, early_stopping, reduce_lr]
        )

        # Save the final model weights separately
        os.makedirs("best_model", exist_ok=True)
        self.model.save_weights("best_model/final_weights")

    def evaluate(self, test_data):
        """
        Evaluate model performance

        Args:
            test_data: Tuple of (test_images, test_labels)
        """
        test_images, test_labels = test_data
        results = self.model.evaluate(
            test_images,
            test_labels,
            verbose=1
        )

        metrics = {
            'test_loss': results[0],
            'test_accuracy': results[1]
        }
        return metrics
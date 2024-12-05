import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import cv2
import os
from datetime import datetime


# 1. Data Loading and Preprocessing
class DataLoader:
    def __init__(self, data_path):
        self.data_path = data_path
        self.image_size = (48, 48)  # Standard size for FER2013+
        self.num_classes = 7  # Number of emotion classes

    def load_fer2013plus(self):
        """
        Load and preprocess the FER2013+ dataset from directory structure
        where images are organized in emotion-specific folders
        Returns preprocessed images and labels as numpy arrays
        """
        # Emotion mapping - update this according to your folder names
        emotion_categories = {
            'angry': 0,
            'disgust': 1,
            'fear': 2,
            'happy': 3,
            'neutral': 4,
            'sad': 5,
            'surprise': 6
        }

        def load_from_directory(base_path):
            images = []
            labels = []

            # Iterate through each emotion category
            for emotion_folder, emotion_label in emotion_categories.items():
                folder_path = os.path.join(base_path, emotion_folder)

                if not os.path.exists(folder_path):
                    print(f"Warning: {folder_path} does not exist")
                    continue

                print(f"Loading {emotion_folder} images from {folder_path}")

                # Load all images from the emotion folder
                for image_file in os.listdir(folder_path):
                    if not image_file.lower().endswith(('.jpg', '.jpeg')):
                        continue

                    try:
                        # Read and preprocess image
                        image_path = os.path.join(folder_path, image_file)
                        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

                        if image is None:
                            print(f"Failed to load image: {image_path}")
                            continue

                        # Preprocess image
                        image = self.preprocess_image(image)
                        image = image.reshape(48, 48, 1)  # Add channel dimension

                        # Convert label to one-hot encoding
                        label = tf.keras.utils.to_categorical(emotion_label, self.num_classes)

                        images.append(image)
                        labels.append(label)

                    except Exception as e:
                        print(f"Error processing {image_path}: {str(e)}")
                        continue

            return np.array(images), np.array(labels)

        # Load training data
        print("\nLoading training data...")
        train_path = os.path.join(self.data_path, 'train')
        train_images, train_labels = load_from_directory(train_path)

        # Load test data
        print("\nLoading test data...")
        test_path = os.path.join(self.data_path, 'test')
        test_images, test_labels = load_from_directory(test_path)

        # Split training data to create validation set
        train_images, valid_images, train_labels, valid_labels = train_test_split(
            train_images, train_labels, test_size=0.2, random_state=42)

        print(f"\nDataset loaded successfully:")
        print(f"Training set: {train_images.shape[0]} images")
        print(f"Validation set: {valid_images.shape[0]} images")
        print(f"Test set: {test_images.shape[0]} images")

        return (train_images, train_labels), (valid_images, valid_labels), (test_images, test_labels)

    def preprocess_image(self, image):
        """
        Preprocess individual images
        - Normalize pixel values
        - Resize to standard size
        - Convert to grayscale if needed
        """
        image = cv2.resize(image, self.image_size)
        image = image.astype('float32') / 255.0
        return image

    def augment_data(self, images, labels):
        """
        Apply data augmentation techniques
        - Random rotation
        - Random zoom
        - Random horizontal flip
        """
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        return datagen.flow(images, labels, batch_size=32)






import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import cv2
import os
from datetime import datetime


class DataLoader:
    def __init__(self, data_path):
        self.data_path = data_path
        self.image_size = (48, 48)  # Standard size for FER2013+
        self.num_classes = 7  # Number of emotion classes
        self.emotion_categories = {
            'angry': 0,
            'disgust': 1,
            'fear': 2,
            'happy': 3,
            'neutral': 4,
            'sad': 5,
            'surprise': 6
        }

    def load_fer2013plus(self):
        """
        Load and preprocess the FER2013+ dataset
        """
        def load_from_directory(base_path):
            images, labels = [], []
            for emotion_folder, emotion_label in self.emotion_categories.items():
                folder_path = os.path.join(base_path, emotion_folder)
                if not os.path.exists(folder_path):
                    print(f"Warning: {folder_path} does not exist")
                    continue
                for image_file in os.listdir(folder_path):
                    if not image_file.lower().endswith(('.jpg', '.jpeg')):
                        continue
                    try:
                        image_path = os.path.join(folder_path, image_file)
                        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                        if image is None:
                            continue
                        image = self.preprocess_image(image)
                        image = image.reshape(48, 48, 1)  # Add channel dimension
                        label = tf.keras.utils.to_categorical(emotion_label, self.num_classes)
                        images.append(image)
                        labels.append(label)
                    except Exception as e:
                        print(f"Error processing {image_path}: {e}")
            return np.array(images), np.array(labels)

        train_path = os.path.join(self.data_path, 'train')
        test_path = os.path.join(self.data_path, 'test')
        train_images, train_labels = load_from_directory(train_path)
        test_images, test_labels = load_from_directory(test_path)
        train_images, valid_images, train_labels, valid_labels = train_test_split(
            train_images, train_labels, test_size=0.2, random_state=42)
        return (train_images, train_labels), (valid_images, valid_labels), (test_images, test_labels)

    def preprocess_image(self, image):
        """
        Preprocess images by resizing, normalizing, and converting to grayscale.
        """
        image = cv2.resize(image, self.image_size)
        image = image.astype('float32') / 255.0
        return image

    def augment_data(self, images, labels):
        """
        Apply advanced data augmentation using albumentations
        """
        from albumentations import Compose, HorizontalFlip, RandomBrightnessContrast, ShiftScaleRotate
        aug = Compose([
            HorizontalFlip(p=0.5),
            RandomBrightnessContrast(p=0.5),
            ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        ])
        augmented_images, augmented_labels = [], []
        for image, label in zip(images, labels):
            augmented = aug(image=image.squeeze())
            augmented_image = augmented['image']
            augmented_images.append(augmented_image.reshape(48, 48, 1))
            augmented_labels.append(label)
        return np.array(augmented_images), np.array(augmented_labels)







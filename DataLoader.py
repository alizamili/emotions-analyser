import numpy as np
import pandas as pd
import tensorflow as tf
import os
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow.keras.preprocessing.image
from tqdm import tqdm


class DataLoader:
    def __init__(self, data_path):
        self.data_path = data_path
        self.image_size = (48, 48)  # Standard size for FER2013+
        self.num_classes = 7  # Number of emotion classes

    def preprocess_image(self, image):
        """
        Preprocess individual images using PIL
        - Normalize pixel values
        - Resize to standard size
        - Convert to grayscale if needed
        """
        # Convert to grayscale if it isn't already
        if image.mode != 'L':
            image = image.convert('L')

        # Resize image
        image = image.resize(self.image_size, Image.Resampling.LANCZOS)

        # Convert to numpy array and normalize
        image = np.array(image, dtype='float32')
        image = image / 255.0

        return image

    def load_from_directory(self, base_path):
        images = []
        labels = []

        # Emotion mapping
        emotion_categories = {
            'angry': 0,
            'disgust': 1,
            'fear': 2,
            'happy': 3,
            'neutral': 4,
            'sad': 5,
            'surprise': 6
        }

        # Iterate through each emotion category
        for emotion_folder, emotion_label in emotion_categories.items():
            folder_path = os.path.join(base_path, emotion_folder)

            if not os.path.exists(folder_path):
                print(f"Warning: {folder_path} does not exist")
                continue

            print(f"Loading {emotion_folder} images from {folder_path}")

            # Load all images from the emotion folder
            image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

            for image_file in tqdm(image_files, desc=f"Processing {emotion_folder}"):
                try:
                    # Read image using PIL
                    image_path = os.path.join(folder_path, image_file)
                    with Image.open(image_path) as img:
                        # Preprocess image
                        image = self.preprocess_image(img)
                        image = image.reshape(48, 48, 1)  # Add channel dimension

                        # Convert label to one-hot encoding
                        label = tf.keras.utils.to_categorical(emotion_label, self.num_classes)

                        images.append(image)
                        labels.append(label)

                except Exception as e:
                    print(f"Error processing {image_path}: {str(e)}")
                    continue

        if not images:
            raise ValueError(f"No valid images found in {base_path}")

        return np.array(images), np.array(labels)

    def load_fer2013plus(self):
        """
        Load and preprocess the FER2013+ dataset
        Returns preprocessed images and labels as numpy arrays
        """
        try:
            # Load training data
            print("\nLoading training data...")
            train_path = os.path.join(self.data_path, 'train')
            train_images, train_labels = self.load_from_directory(train_path)

            # Load test data
            print("\nLoading test data...")
            test_path = os.path.join(self.data_path, 'test')
            test_images, test_labels = self.load_from_directory(test_path)

            # Split training data to create validation set
            train_images, valid_images, train_labels, valid_labels = train_test_split(
                train_images, train_labels, test_size=0.2, random_state=42)

            print(f"\nDataset loaded successfully:")
            print(f"Training set: {train_images.shape[0]} images")
            print(f"Validation set: {valid_images.shape[0]} images")
            print(f"Test set: {test_images.shape[0]} images")

            return (train_images, train_labels), (valid_images, valid_labels), (test_images, test_labels)

        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            raise

    # def augment_data(self, images, labels):
    #     """
    #     Apply data augmentation techniques
    #     - Random rotation
    #     - Random zoom
    #     - Random horizontal flip
    #     """
    #     datagen = ImageDataGenerator(
    #         rotation_range=20,
    #         width_shift_range=0.2,
    #         height_shift_range=0.2,
    #         horizontal_flip=True,
    #         fill_mode='nearest'
    #     )
    #     return datagen.flow(images, labels, batch_size=32)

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
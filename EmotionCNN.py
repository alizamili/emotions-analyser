import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import cv2
import os
from datetime import datetime
from tensorflow.keras import regularizers

# 2. Model Architecture
class EmotionCNN(models.Model):

    def __init__(self):
        super(EmotionCNN, self).__init__()
        self.conv1 = layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1))
        self.conv2 = layers.Conv2D(64, (3, 3), activation='relu')
        self.conv3 = layers.Conv2D(128, (3, 3), activation='relu')
        self.pool = layers.MaxPooling2D((2, 2))
        self.dropout1 = layers.Dropout(0.25)
        self.dropout2 = layers.Dropout(0.5)
        self.flatten = layers.Flatten()
        self.dense1 = layers.Dense(512, activation='relu')
        self.dense2 = layers.Dense(7, activation='softmax')

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.pool(x)
        x = self.dropout1(x)

        x = self.conv2(x)
        x = self.pool(x)
        x = self.dropout1(x)

        x = self.conv3(x)
        x = self.pool(x)
        x = self.dropout1(x)

        x = self.flatten(x)
        x = self.dense1(x)
        x = self.dropout2(x)
        return self.dense2(x)




import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os
from datetime import datetime
from tensorflow.keras import regularizers

# 2. Model Architecture
class EmotionCNN(models.Model):
    def __init__(self):
        super(EmotionCNN, self).__init__()
        # Initial layers
        self.conv1_1 = layers.Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal',
                                     kernel_regularizer=regularizers.l2(0.001))
        self.bn1_1 = layers.BatchNormalization()
        self.conv1_2 = layers.Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal',
                                     kernel_regularizer=regularizers.l2(0.001))
        self.bn1_2 = layers.BatchNormalization()

        # Second block
        self.conv2_1 = layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal',
                                     kernel_regularizer=regularizers.l2(0.001))
        self.bn2_1 = layers.BatchNormalization()
        self.conv2_2 = layers.Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal',
                                     kernel_regularizer=regularizers.l2(0.001))
        self.bn2_2 = layers.BatchNormalization()

        # Third block
        self.conv3_1 = layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal',
                                     kernel_regularizer=regularizers.l2(0.001))
        self.bn3_1 = layers.BatchNormalization()
        self.conv3_2 = layers.Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal',
                                     kernel_regularizer=regularizers.l2(0.001))
        self.bn3_2 = layers.BatchNormalization()

        self.pool = layers.MaxPooling2D((2, 2))
        self.dropout1 = layers.Dropout(0.25)
        self.global_pool = layers.GlobalAveragePooling2D()

        # Dense layers
        self.dense1 = layers.Dense(512, kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(0.001))
        self.bn_dense1 = layers.BatchNormalization()
        self.dense2 = layers.Dense(256, kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(0.001))
        self.bn_dense2 = layers.BatchNormalization()
        self.dropout2 = layers.Dropout(0.5)
        self.dense3 = layers.Dense(7, activation='softmax')
        self.leaky_relu = layers.LeakyReLU(alpha=0.1)

    def call(self, inputs):
        # First block
        x = self.conv1_1(inputs)
        x = self.bn1_1(x)
        x = self.leaky_relu(x)
        x = self.conv1_2(x)
        x = self.bn1_2(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout1(x)

        # Second block
        x = self.conv2_1(x)
        x = self.bn2_1(x)
        x = self.leaky_relu(x)
        x = self.conv2_2(x)
        x = self.bn2_2(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout1(x)

        # Third block
        x = self.conv3_1(x)
        x = self.bn3_1(x)
        x = self.leaky_relu(x)
        x = self.conv3_2(x)
        x = self.bn3_2(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout1(x)

        x = self.global_pool(x)

        # Dense layers
        x = self.dense1(x)
        x = self.bn_dense1(x)
        x = self.leaky_relu(x)
        x = self.dropout2(x)

        x = self.dense2(x)
        x = self.bn_dense2(x)
        x = self.leaky_relu(x)
        x = self.dropout2(x)

        return self.dense3(x)
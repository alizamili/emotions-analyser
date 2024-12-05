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


class EmotionCNN(models.Model):
    def __init__(self):
        super(EmotionCNN, self).__init__()
        self.conv1 = layers.Conv2D(32, (3, 3), kernel_initializer='he_normal', activation=None, kernel_regularizer=regularizers.l2(0.01))
        self.bn1 = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(64, (3, 3), kernel_initializer='he_normal', activation=None, kernel_regularizer=regularizers.l2(0.01))
        self.bn2 = layers.BatchNormalization()
        self.conv3 = layers.Conv2D(128, (3, 3), kernel_initializer='he_normal', activation=None, kernel_regularizer=regularizers.l2(0.01))
        self.bn3 = layers.BatchNormalization()
        self.pool = layers.MaxPooling2D((2, 2))
        self.dropout1 = layers.Dropout(0.25)
        self.global_pool = layers.GlobalAveragePooling2D()
        self.dense1 = layers.Dense(512, kernel_initializer='he_normal', activation=None, kernel_regularizer=regularizers.l2(0.01))
        self.bn_dense = layers.BatchNormalization()
        self.dropout2 = layers.Dropout(0.5)
        self.dense2 = layers.Dense(7, activation='softmax')
        self.leaky_relu = layers.LeakyReLU(alpha=0.1)

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout1(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.leaky_relu(x)
        x = self.pool(x)
        x = self.dropout1(x)

        x = self.global_pool(x)
        x = self.dense1(x)
        x = self.bn_dense(x)
        x = self.leaky_relu(x)
        x = self.dropout2(x)
        return self.dense2(x)


# utils/data_loader.py
import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import os

class DataLoader:
    def __init__(self, data_path, img_size=(224, 224), batch_size=32):
        self.data_path = data_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.class_names = ['NORMAL', 'PNEUMONIA']
        
    def create_data_generators(self):
        """Crée les générateurs de données pour l'entraînement et la validation"""
        
        # Data augmentation pour l'entraînement
        train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # Pas d'augmentation pour la validation et le test
        test_val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255
        )
        
        # Générateurs de données
        train_generator = train_datagen.flow_from_directory(
            os.path.join(self.data_path, 'train'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            classes=self.class_names
        )
        
        val_generator = test_val_datagen.flow_from_directory(
            os.path.join(self.data_path, 'val'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            classes=self.class_names
        )
        
        test_generator = test_val_datagen.flow_from_directory(
            os.path.join(self.data_path, 'test'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            classes=self.class_names,
            shuffle=False
        )
        
        return train_generator, val_generator, test_generator
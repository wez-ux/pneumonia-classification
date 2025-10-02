# training/train_model.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

class PneumoniaClassifier:
    def __init__(self, img_size=(224, 224), num_classes=1):
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None
        
    def create_model(self):
        """Crée le modèle CNN avec transfer learning"""
        
        # Charger VGG16 pré-entraîné
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Geler les couches du base model
        base_model.trainable = False
        
        # Ajouter des couches personnalisées
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        predictions = Dense(self.num_classes, activation='sigmoid')(x)
        
        # Créer le modèle final
        self.model = Model(inputs=base_model.input, outputs=predictions)
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """Compile le modèle"""
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
    
    def train(self, train_generator, val_generator, epochs=20):
        """Entraîne le modèle"""
        
        # Callbacks
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-7
        )
        
        # Entraînement
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        return history
    
    def save_model(self, filepath):
        """Sauvegarde le modèle"""
        self.model.save(filepath)
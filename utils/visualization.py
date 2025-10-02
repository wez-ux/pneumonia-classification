# utils/visualization.py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

class Visualizer:
    def __init__(self):
        plt.style.use('default')
        
    def plot_sample_images(self, generator, class_names, num_images=8):
        """Affiche un échantillon d'images"""
        images, labels = next(generator)
        
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        
        for i in range(num_images):
            axes[i].imshow(images[i])
            axes[i].set_title(f'{class_names[int(labels[i])]}')
            axes[i].axis('off')
            
        plt.tight_layout()
        return fig
        
    def plot_training_history(self, history):
        """Affiche l'historique d'entraînement"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Courbe de précision
        ax1.plot(history.history['accuracy'], label='Train Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Courbe de loss
        ax2.plot(history.history['loss'], label='Train Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        return fig
        
    def plot_confusion_matrix(self, y_true, y_pred, class_names):
        """Affiche la matrice de confusion"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        return plt.gcf()
# Classification des Radiographies Pulmonaires

Ce projet utilise le deep learning pour détecter la pneumonie à partir de radiographies pulmonaires.

## 📋 Description

Modèle de classification binaire (NORMAL/PNEUMONIA) utilisant:
- Transfer learning avec VGG16
- Data augmentation
- Early stopping et learning rate scheduling

## 🚀 Installation

1. Cloner le repository:
```bash
git clone https://github.com/wez-ux/pneumonia-classification.git
cd pneumonia-classification

## Installer les dépendances
pip install -r requirements.txt

## 🏃‍♂️ Utilisation
python -m training.train_model

ou
jupyter notebook pneumonia_classification.ipynb

## Application Web
streamlit run app.py


or push an existing repository from the command line
git remote add origin https://github.com/wez-ux/pneumonia-classification.git
git branch -M main
git push -u origin main

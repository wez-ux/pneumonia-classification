# app.py
import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import cv2

# Configuration de la page
st.set_page_config(
    page_title="Détection de Pneumonie",
    page_icon="🫁",
    layout="wide"
)

# Titre
st.title("🫁 Classification des Radiographies Pulmonaires")
st.markdown("""
Cette application utilise un modèle de deep learning pour détecter la pneumonie 
à partir de radiographies pulmonaires.
""")

# Chargement du modèle
@st.cache_resource
def load_model():
    model = keras.models.load_model('models/pneumonia_model.h5')
    return model

try:
    model = load_model()
    st.success("Modèle chargé avec succès!")
except:
    st.error("Erreur lors du chargement du modèle")

# Upload d'image
uploaded_file = st.file_uploader(
    "Choisissez une radiographie pulmonaire",
    type=['jpg', 'jpeg', 'png']
)

if uploaded_file is not None:
    # Affichage de l'image
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption="Image uploadée", use_column_width=True)
    
    # Prétraitement
    img_array = np.array(image)
    if len(img_array.shape) == 2:  # Image en niveaux de gris
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:  # Image RGBA
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    
    img_array = cv2.resize(img_array, (224, 224))
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Prédiction
    with col2:
        st.subheader("Résultats")
        prediction = model.predict(img_array)[0][0]
        
        # Affichage des résultats
        if prediction > 0.5:
            st.error(f"**PNEUMONIE DÉTECTÉE**")
            st.metric("Confiance", f"{prediction*100:.2f}%")
            st.warning("⚠️ Consultez un médecin pour un diagnostic complet.")
        else:
            st.success(f"**RADIOLOGIE NORMALE**")
            st.metric("Confiance", f"{(1-prediction)*100:.2f}%")
            st.info("✅ Aucun signe de pneumonie détecté.")
        
        # Barre de progression
        st.progress(float(prediction))
        st.caption(f"Score de pneumonie: {prediction:.4f}")

# Informations supplémentaires
with st.expander("ℹ️ À propos de ce projet"):
    st.markdown("""
    **Dataset utilisé:** Chest X-Ray Images (Pneumonia) de Kaggle
    
    **Architecture:** VGG16 avec transfer learning
    
    **Classes:**
    - NORMAL: Radiographie sans signe de pneumonie
    - PNEUMONIA: Radiographie montrant des signes de pneumonie
    
    **⚠️ Note importante:** 
    Cette application est destinée à des fins éducatives uniquement. 
    Ne pas utiliser pour des diagnostics médicaux réels.
    """)
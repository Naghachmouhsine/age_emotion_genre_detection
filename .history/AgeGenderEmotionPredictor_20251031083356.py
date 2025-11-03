import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

class AgeGenderEmotionPredictor:
    def __init__(self):
        # Créer les chemins des modèles
        emotion_path = os.path.join('emotion', 'output', 'emotion_model.keras')
        age_path = os.path.join('age', 'output', 'age_model_pretrained.h5')
        gender_path = os.path.join('gendre', 'output', 'gender_model.keras')

        # Labels
        self.age_ranges = ['1-2', '3-9', '10-20', '21-27', '28-45', '46-65', '66-116']
        self.gender_labels = ['male', 'female']
        self.emotion_labels = ['positive', 'negative', 'neutral']

        # Charger les modèles
        self.emotion_model = load_model(emotion_path)
        self.age_model = load_model(age_path)
        self.gender_model = load_model(gender_path)

    def predict_on_image(self, face_img, use_mtcnn=False):
        """
        Prédit l'âge, le genre et l'émotion d'une seule image de visage.
        """
        # Conversion en grayscale pour les modèles
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

        # Préparer l'image pour émotion
        roi_gray = cv2.resize(gray, (48, 48))
        roi_gray = cv2.equalizeHist(roi_gray)
        roi = np.expand_dims(roi_gray.astype('float') / 255.0, axis=0)

        # Émotion
        emotion_pred = self.emotion_labels[np.argmax(self.emotion_model.predict(roi, verbose=0))]

        # Préparer image pour genre
        gender_img = cv2.resize(gray, (100, 100))
        gender_input = np.expand_dims(gender_img, axis=0)
        gender_pred = self.gender_labels[np.argmax(self.gender_model.predict(gender_input, verbose=0))]

        # Préparer image pour âge
        age_img = cv2.resize(gray, (200, 200)).reshape(-1, 200, 200, 1)
        age_pred = self.age_ranges[np.argmax(self.age_model.predict(age_img, verbose=0))]

        return [{
            "age": age_pred,
            "gender": gender_pred,
            "emotion": emotion_pred
        }]

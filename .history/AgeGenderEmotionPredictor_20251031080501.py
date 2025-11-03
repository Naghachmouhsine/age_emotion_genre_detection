import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from mtcnn import MTCNN


class AgeGenderEmotionPredictor:
    """Classe pour prédire l'âge, le genre et l'émotion d'un visage à partir d'une image."""

    def __init__(self,
                 emotion_model_path='emotion/output/emotion_model.keras',
                 age_model_path='age/output/age_model_pretrained.h5',
                 gender_model_path='gendre/output/gender_model.keras'):
        """
        Initialise les modèles et les labels.
        """

        # Labels
        self.age_ranges = ['1-2', '3-9', '10-20', '21-27', '28-45', '46-65', '66-116']
        self.gender_labels = ['male', 'female']
        self.emotion_labels = ['positive', 'negative', 'neutral']

        # Vérifier les chemins
        self._check_model_paths([emotion_model_path, age_model_path, gender_model_path])

        # Charger les modèles
        self.emotion_model = load_model(emotion_model_path)
        self.age_model = load_model(age_model_path)
        self.gender_model = load_model(gender_model_path)

        # Détecteur de visage
        self.face_detector = MTCNN()

    def _check_model_paths(self, model_paths):
        """Vérifie si tous les modèles existent, sinon lève une exception."""
        for path in model_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model not found at: {path}")

    @staticmethod
    def _preprocess_face(face_img, target_size, gray_scale=True):
        """Prépare une image pour la prédiction."""
        if gray_scale:
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(face_img, target_size, interpolation=cv2.INTER_AREA)
        normalized = resized.astype('float32') / 255.0
        return np.expand_dims(normalized, axis=(0, -1)) if gray_scale else np.expand_dims(normalized, axis=0)

    def _predict_emotion(self, face):
        """Prédit l'émotion."""
        face_input = self._preprocess_face(face, (48, 48))
        pred = self.emotion_model.predict(face_input, verbose=0)
        return self.emotion_labels[np.argmax(pred)]

    def _predict_gender(self, face):
        """Prédit le genre."""
        face_input = self._preprocess_face(face, (100, 100))
        pred = self.gender_model.predict(face_input, verbose=0)
        return self.gender_labels[np.argmax(pred)]

    def _predict_age(self, face):
        """Prédit la tranche d'âge."""
        face_input = self._preprocess_face(face, (200, 200))
        pred = self.age_model.predict(face_input, verbose=0)
        return self.age_ranges[np.argmax(pred)]

    def predict_on_image(self, image, use_mtcnn=True):
        """
        Prédit l'âge, le genre et l'émotion pour chaque visage détecté.
        Si use_mtcnn=False, il attend une liste de bounding boxes (YOLO par ex.).
        """
        output_image = image.copy()

        # Détection des visages
        if use_mtcnn:
            faces = self.face_detector.detect_faces(image)
            boxes = [face['box'] for face in faces if 'box' in face]
        else:
            boxes = []  # à remplir si YOLO fournit les coordonnées

        results = []

        for i, (x, y, w, h) in enumerate(boxes, start=1):
            x, y = max(0, x), max(0, y)
            face = image[y:y + h, x:x + w]
            if face.size == 0:
                continue

            emotion = self._predict_emotion(face)
            gender = self._predict_gender(face)
            age = self._predict_age(face)

            label = f"{i}: {gender}, {age}, {emotion}"
            cv2.rectangle(output_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(output_image, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (36, 255, 12), 2)

            results.append({
                'id': i,
                'box': (x, y, w, h),
                'age': age,
                'gender': gender,
                'emotion': emotion
            })

        return output_image, results

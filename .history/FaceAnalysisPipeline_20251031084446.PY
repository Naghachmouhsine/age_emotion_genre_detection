import cv2
import base64
import numpy as np
from age_gender_emotion_predictor import AgeGenderEmotionPredictor
from face_detector import FaceDetector

class FaceAnalysisPipeline:
    def __init__(self):
        self.detector = FaceDetector()
        self.predictor = AgeGenderEmotionPredictor()

    def analyze(self, frame, user_id="anonymous"):
        """
        Détecte les visages, prédit âge/genre/émotion, annoter l'image et renvoie JSON + image base64.
        """
        faces = self.detector.detect_faces(frame)
        annotated_frame = frame.copy()
        predictions = []

        for i, face_data in enumerate(faces, start=1):
            face_img = face_data["face"]
            box = face_data["box"]
            conf = face_data["confidence"]

            pred = self.predictor.predict_on_image(face_img)[0]
            pred["id"] = i
            pred["box"] = box
            pred["confidence"] = round(conf, 2)
            predictions.append(pred)

            # Annotation
            label = f"{pred['gender']}, {pred['age']}, {pred['emotion']}"
            xmin, ymin, xmax, ymax = box
            cv2.rectangle(annotated_frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.putText(annotated_frame, label, (xmin, ymin - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (36, 255, 12), 2)

        # Encodage en base64
        _, buffer = cv2.imencode(".jpg", annotated_frame)
        image_base64 = base64.b64encode(buffer).decode("utf-8")

        return {
            "user": user_id,
            "num_faces": len(predictions),
            "predictions": predictions,
            "image_base64": image_base64
        }

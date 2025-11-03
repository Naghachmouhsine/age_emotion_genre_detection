import cv2
from ultralytics import YOLO
import os
class FaceDetector:
    def __init__(self, conf_threshold=0.5):
        model_path=os.path.join("models","yolov8n-face.pt")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect_faces(self, frame):
        """
        Détecte les visages dans une image et renvoie la liste des crops.
        """
        results = self.model(frame)
        faces_detected = []

        for result in results:
            for box in result.boxes:
                xmin, ymin, xmax, ymax = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                if conf < self.conf_threshold:
                    continue
                face_img = frame[ymin:ymax, xmin:xmax]
                if face_img.size == 0:
                    continue
                faces_detected.append({"face": face_img, "box": [xmin, ymin, xmax, ymax], "confidence": conf})

        return faces_detected

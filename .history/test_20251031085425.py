import cv2
from face_analysis_pipeline import FaceAnalysisPipeline  # ta classe combinée

# Chemin de l'image d'entrée
input_image_path = "test.jpg"     # ← mets ton image ici
output_image_path = "result.jpg"  # ← l'image annotée sera sauvegardée ici

# Charger la pipeline (YOLO + modèles Keras)
pipeline = FaceAnalysisPipeline()

# Lire l'image avec OpenCV
frame = cv2.imread(input_image_path)
if frame is None:
    raise ValueError(f"Impossible de lire l'image : {input_image_path}")

# Appliquer la pipeline
result = pipeline.analyze(frame)

print(result)

# Récupérer l'image annotée
image_base64 = result["image_base64"]

# Décoder l'image base64 en image OpenCV
import base64
import numpy as np

img_data = base64.b64decode(image_base64)
img_array = np.frombuffer(img_data, np.uint8)
annotated_img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

# Sauvegarder l'image annotée
cv2.imwrite(output_image_path, annotated_img)

print(f"✅ Analyse terminée. Image annotée sauvegardée : {output_image_path}")
print(f"Nombre de visages détectés : {result['num_faces']}")
for i,p in enumerate(result["predictions"]):
    print(f"Face {p['id']}: {p['gender']}, {p['age']}, {p['emotion']}")

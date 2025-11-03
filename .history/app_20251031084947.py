from flask import Flask, request, jsonify
import numpy as np
import cv2
from face_analysis_pipeline import FaceAnalysisPipeline  # ta classe combinée

# Initialisation du serveur et de la pipeline
app = Flask(__name__)
pipeline = FaceAnalysisPipeline()  # charge YOLO + modèles Keras une seule fois

@app.route('/')
def index():
    return jsonify({"message": "API Face Analysis prête 🚀"})


@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Endpoint pour analyser une image :
    - Détecte les visages avec YOLOv8
    - Prédit âge, genre et émotion
    - Renvoie JSON + image annotée en base64
    """
    try:
        # Vérifier si l'image est envoyée
        if 'image' not in request.files:
            return jsonify({"error": "Aucune image envoyée"}), 400

        file = request.files['image']
        user_id = request.form.get("user", "anonymous")

        # Convertir l'image en array OpenCV
        img_bytes = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Impossible de lire l'image"}), 400

        # Pipeline : détection + prédiction + annotation
        result = pipeline.analyze(frame, user_id=user_id)

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    # Pour dev local
    app.run(host='0.0.0.0', port=5000, debug=True)

import base64
import io
from typing import Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from FaceAnalysisPipeline import FaceAnalysisPipeline


@st.cache_resource(show_spinner="Chargement des modeles...")
def load_pipeline() -> FaceAnalysisPipeline:
    return FaceAnalysisPipeline()


def decode_base64_image(image_b64: str) -> Optional[np.ndarray]:
    try:
        decoded = base64.b64decode(image_b64)
    except Exception:
        return None
    array = np.frombuffer(decoded, dtype=np.uint8)
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def determine_action(emotion: str) -> Tuple[str, str, str]:
    normalized = (emotion or "").strip().lower()
    if normalized == "positive":
        return "L'utilisateur n'a pas besoin d'aide", "Laisser le client tranquille", "ok"
    if normalized in {"negative", "neutral"}:
        return "L'utilisateur a besoin d'aide", "Assistance personnalisee", "alert"
    return "Observation", "Observer discretement et rester disponible", "warning"


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .diagram-row {
                display: flex;
                gap: 1rem;
                align-items: stretch;
                margin-bottom: 1.5rem;
            }
            .diagram-card {
                flex: 1;
                border: 1px solid #d9d9d9;
                border-radius: 12px;
                padding: 1rem;
                background: #ffffff;
                box-shadow: 0 2px 6px rgba(0,0,0,0.05);
            }
            .diagram-card.title {
                flex: 0.7;
            }
            .diagram-title {
                font-weight: 700;
                margin-bottom: 0.5rem;
                font-size: 1rem;
                text-align: center;
            }
            .diagram-text {
                font-size: 0.9rem;
                text-align: center;
                color: #4c4c4c;
            }
            .diagram-arrow {
                display: flex;
                flex-direction: column;
                justify-content: center;
                font-size: 2rem;
                color: #4c4c4c;
                padding: 0 0.3rem;
            }
            .legend-row {
                display: flex;
                gap: 1rem;
                margin-bottom: 1.5rem;
            }
            .legend-card {
                flex: 1;
                border-radius: 12px;
                padding: 1rem;
                color: #ffffff;
                font-weight: 600;
                text-align: center;
                box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            }
            .legend-card.ok {
                background: #2e8b57;
            }
            .legend-card.alert {
                background: #c62828;
            }
            .legend-text {
                margin-top: 0.5rem;
                font-weight: 400;
                font-size: 0.95rem;
            }
            .prediction-card {
                border: 1px solid #e6e6e6;
                border-radius: 12px;
                padding: 1rem 1.5rem;
                margin-bottom: 1rem;
                background: #ffffff;
                box-shadow: 0 2px 6px rgba(0,0,0,0.05);
            }
            .prediction-header {
                font-weight: 700;
                margin-bottom: 0.8rem;
            }
            .prediction-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.8rem;
                margin-bottom: 1rem;
            }
            .prediction-pill {
                padding: 0.6rem 0.75rem;
                border-radius: 10px;
                background: #f5f6f8;
                font-size: 0.95rem;
                text-align: center;
            }
            .action-banner {
                border-radius: 10px;
                padding: 0.8rem;
                font-weight: 600;
                text-align: center;
            }
            .action-banner.ok {
                background: #e5f4ec;
                color: #24573b;
                border: 1px solid #2e8b57;
            }
            .action-banner.alert {
                background: #fdecea;
                color: #8a1f11;
                border: 1px solid #c62828;
            }
            .action-banner.warning {
                background: #fff4e5;
                color: #8a5a00;
                border: 1px solid #ffb020;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_overview_diagram() -> None:
    st.subheader("Scenario magasin")
    st.markdown(
        """
        <div class="diagram-row">
            <div class="diagram-card">
                <div class="diagram-title">Client dans le magasin</div>
                <div class="diagram-text">La camera d'entree capture le visage du client.</div>
            </div>
            <div class="diagram-arrow">&#8594;</div>
            <div class="diagram-card title">
                <div class="diagram-title">Systeme de detection</div>
                <div class="diagram-text">
                    L'image est envoyee au modele ML qui predit l'age, le genre et l'emotion.
                </div>
            </div>
            <div class="diagram-arrow">&#8594;</div>
            <div class="diagram-card">
                <div class="diagram-title">Employe en magasin</div>
                <div class="diagram-text">
                    Recoit l'indication du comportement client pour adapter son intervention.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_action_legend() -> None:
    st.subheader("Actions recommandees")
    st.markdown(
        """
        <div class="legend-row">
            <div class="legend-card ok">
                L'utilisateur n'a pas besoin d'aide
                <div class="legend-text">Action conseillee : laisser le client tranquille</div>
            </div>
            <div class="legend-card alert">
                L'utilisateur a besoin d'aide
                <div class="legend-text">Action conseillee : assistance personnalisee</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction(index: int, prediction: dict) -> None:
    age = prediction.get("age", "?")
    gender = prediction.get("gender", "?")
    emotion = prediction.get("emotion", "?")

    banner_title, banner_action, banner_level = determine_action(emotion)

    st.markdown(
        f"""
        <div class="prediction-card">
            <div class="prediction-header">Client {index + 1}</div>
            <div class="prediction-grid">
                <div class="prediction-pill">Age estime : <strong>{age}</strong></div>
                <div class="prediction-pill">Genre : <strong>{gender.capitalize()}</strong></div>
                <div class="prediction-pill">Emotion : <strong>{emotion.capitalize()}</strong></div>
            </div>
            <div class="action-banner {banner_level}">
                {banner_title} - {banner_action}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Assistant magasin - Detection clients", layout="wide")
    inject_styles()

    st.title("Assistant magasin : age, genre et emotion")
    st.write(
        "Capturez ou televersez une image client pour obtenir une recommandation claire a destination des equipes en magasin."
    )

    render_overview_diagram()
    render_action_legend()

    pipeline = load_pipeline()

    with st.sidebar:
        st.header("Parametres")
        threshold = st.slider(
            "Seuil de confiance (YOLO)",
            min_value=0.10,
            max_value=0.90,
            value=float(pipeline.detector.conf_threshold),
            step=0.05,
        )
        pipeline.detector.conf_threshold = threshold
        st.write(
            "Diminuez le seuil si aucun visage n'est trouve. Augmentez-le si trop de detections parasites apparaissent."
        )
        st.write("La capture camera simule le flux d'entree magasin.")

    frame: Optional[np.ndarray] = None
    input_mode = st.radio(
        "Source de l'image",
        ("Televersement", "Camera (simulation)"),
        horizontal=True,
    )

    if input_mode == "Televersement":
        uploaded_file = st.file_uploader("Importer une image", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    else:
        camera_photo = st.camera_input("Capture immediate")
        if camera_photo is not None:
            file_bytes = np.asarray(bytearray(camera_photo.getvalue()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if frame is None:
        st.info("Ajoutez une image pour lancer l'analyse client.")
        return

    col_original, col_results = st.columns(2)
    with col_original:
        st.subheader("Image recue")
        st.image(bgr_to_rgb(frame), channels="RGB", use_column_width=True)

    with st.spinner("Analyse en cours..."):
        try:
            result = pipeline.analyze(frame)
        except Exception as error:
            st.error(f"Analyse impossible : {error}")
            return

    annotated = decode_base64_image(result.get("image_base64", ""))
    with col_results:
        st.subheader("Image annotee")
        if annotated is None:
            st.warning("Annotation indisponible.")
        else:
            st.image(bgr_to_rgb(annotated), channels="RGB", use_column_width=True)
            ok, buffer = cv2.imencode(".jpg", annotated)
            if ok:
                st.download_button(
                    "Telecharger l'image annotee",
                    data=io.BytesIO(buffer.tobytes()),
                    file_name="client_annote.jpg",
                    mime="image/jpeg",
                )

    num_faces = result.get("num_faces", 0)
    st.markdown(f"### Visages detectes : **{num_faces}**")

    predictions = result.get("predictions", [])
    if not predictions:
        st.info(
            "Aucun visage exploitable n'a ete detecte. Essayez un angle plus frontal "
            "ou ajustez le seuil de detection."
        )
        return

    for idx, pred in enumerate(predictions):
        render_prediction(idx, pred)


if __name__ == "__main__":
    main()

from pathlib import Path
import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image

from src.image_processing import (
    preprocess_image, segment_characters, draw_detections, normalize_character
)

from src.image_processing import (
    preprocess_image, segment_characters, draw_detections
)
from src.recognition import prepare_character_for_model, decode_label

st.set_page_config(
    page_title="Handwriting Recognition",
    page_icon="✍️",
    layout="wide"
)

MODEL_PATH = Path("models/knn_hog_pipeline.joblib")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    saved = joblib.load(MODEL_PATH)
    estimator = saved.get("pipeline") or saved.get("model")
    if estimator is None:
        raise KeyError(f"Expected 'pipeline' or 'model' key; found {list(saved.keys())}")
    return estimator, saved.get("accuracy")

st.title("✍️ Handwriting Recognition System")
st.caption("Traditional Image Processing • HOG Feature Extraction • KNN Classification")
st.write(
    "Upload a handwritten English letters-and-digits image. "
    "The system preprocesses it, segments connected characters, "
    "and predicts each character."
)

loaded = load_model()
if loaded is None:
    st.error("The trained model was not found. Run `python train.py` first.")
    st.stop()

model, validation_accuracy = loaded
if validation_accuracy is not None:
    st.caption(f"Model validation accuracy: {validation_accuracy:.1%} "
               "(dataset validation; not a guarantee for every uploaded image)")

uploaded = st.file_uploader(
    "Upload a clear handwritten image",
    type=["png", "jpg", "jpeg", "bmp"]
)

if uploaded:
    pil_image = Image.open(uploaded).convert("RGB")
    rgb = np.array(pil_image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    gray, binary = preprocess_image(bgr)
    segmented, lines = segment_characters(binary)

    if not segmented:
        st.warning("No characters were detected. Try a clearer, darker image.")
        st.stop()

    predictions = []
    for item in segmented:
        feature = prepare_character_for_model(item["crop"]).reshape(1, -1)
        predicted_label = model.predict(feature)[0]
        predictions.append(decode_label(predicted_label))

    # Insert spaces when the horizontal gap is substantially larger than normal.
    recognized_lines = []
    offset = 0
    for line in lines:
        line_predictions = []
        line_boxes = sorted(line, key=lambda b: b[0])
        widths = [b[2] for b in line_boxes]
        median_width = float(np.median(widths)) if widths else 1
        previous_right = None

        for box in line_boxes:
            x, y, w, h = box
            if previous_right is not None:
                gap = x - previous_right
                if gap > max(10, 0.55 * median_width):
                    line_predictions.append(" ")
            line_predictions.append(predictions[offset])
            offset += 1
            previous_right = x + w

        recognized_lines.append("".join(line_predictions))

    recognized_text = "\n".join(recognized_lines)
    detected_image = draw_detections(bgr, segmented, predictions)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(rgb, use_container_width=True)
    with col2:
        st.subheader("Detected Characters")
        st.image(cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB),
                 use_container_width=True)

    p1, p2 = st.columns(2)
    with p1:
        st.subheader("Grayscale")
        st.image(gray, clamp=True, use_container_width=True)
    with p2:
        st.subheader("Binary Image")
        st.image(binary, clamp=True, use_container_width=True)

    st.subheader("Recognized Text")
    st.text_area("Output", recognized_text, height=120)

    st.subheader("Segmented Characters")
    cols = st.columns(min(10, len(segmented)))
    for index, item in enumerate(segmented):
        with cols[index % len(cols)]:
            st.image(item["crop"], clamp=True, width=55)
            st.caption(predictions[index])

    st.download_button(
        "Download recognized text",
        data=recognized_text,
        file_name="recognized_text.txt",
        mime="text/plain"
    )

st.divider()
st.caption(
    "Prototype limitations: touching characters, cursive handwriting, "
    "strongly tilted text, and complex page layouts may reduce recognition quality."
)

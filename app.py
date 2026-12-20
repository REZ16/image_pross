from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from src.image_processing import (
    preprocess_image, segment_characters, draw_detections, normalize_character
)
from src.recognition import decode_label

st.set_page_config(
    page_title="Handwriting Recognition",
    page_icon="✍️",
    layout="wide"
)

MODEL_PATH = Path("models/knn_hog_all_csvs.joblib")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    saved = joblib.load(MODEL_PATH)
    if "pipeline" not in saved:
        raise KeyError(f"Expected 'pipeline' in model bundle; found {list(saved.keys())}")
    return saved["pipeline"], saved.get("accuracy")


def canvas_to_rgb(image_data):
    """Convert the RGBA canvas output to an RGB image on a white background.
    Returns None if nothing has been drawn yet."""
    if image_data is None:
        return None
    rgba = image_data.astype(np.float32)
    alpha = rgba[:, :, 3:4] / 255.0
    if alpha.sum() == 0:
        return None
    return (rgba[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)


def build_text(lines, prediction_by_box):
    """Join predictions into text, inserting spaces at large horizontal gaps."""
    recognized_lines = []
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
            line_predictions.append(prediction_by_box[tuple(box)])
            previous_right = x + w

        recognized_lines.append("".join(line_predictions))
    return "\n".join(recognized_lines)


def process_image(rgb, model):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    gray, binary = preprocess_image(bgr)
    segmented, lines = segment_characters(binary)

    if not segmented:
        st.warning("No characters were detected. Try a clearer, darker image "
                   "or a thicker pen.")
        return

    normalized_crops = np.stack(
        [normalize_character(item["crop"]) for item in segmented]
    )
    predictions = [
        decode_label(label) for label in model.predict(normalized_crops)
    ]
    prediction_by_box = {
        tuple(item["box"]): prediction
        for item, prediction in zip(segmented, predictions)
    }

    recognized_text = build_text(lines, prediction_by_box)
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


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title("✍️ Handwriting Recognition System")
st.caption("Traditional Image Processing • HOG Feature Extraction • KNN Classification")
st.write(
    "Draw handwritten English letters and digits on the canvas (mouse, touch "
    "screen or stylus), or upload an image. The system preprocesses it, "
    "segments the characters, and predicts each one."
)

loaded = load_model()
if loaded is None:
    st.error("The trained model was not found. Run the training command in README.md first.")
    st.stop()

model, validation_accuracy = loaded
if validation_accuracy is not None:
    st.caption(f"Model validation accuracy: {validation_accuracy:.1%} "
               "(dataset validation; not a guarantee for every uploaded image)")

input_mode = st.radio(
    "Input method", ["Draw on canvas", "Upload image"], horizontal=True
)

rgb = None

if input_mode == "Upload image":
    uploaded = st.file_uploader(
        "Upload a clear handwritten image",
        type=["png", "jpg", "jpeg", "bmp"]
    )
    if uploaded:
        rgb = np.array(Image.open(uploaded).convert("RGB"))

else:
    c1, c2 = st.columns(2)
    with c1:
        stroke_width = st.slider("Pen thickness", 4, 25, 10)
    with c2:
        canvas_height = st.slider("Canvas height", 150, 500, 300, step=50)

    st.caption(
        "Tip: leave a clear gap between letters so they are not merged, and a "
        "larger gap between words. Use the toolbar below the canvas to undo "
        "or clear."
    )

    canvas = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=stroke_width,
        stroke_color="#000000",
        background_color="#FFFFFF",
        height=canvas_height,
        width=700,
        drawing_mode="freedraw",
        key=f"canvas_{canvas_height}",
    )

    rgb = canvas_to_rgb(canvas.image_data)
    if rgb is None:
        st.info("Draw something on the canvas to get a prediction.")

if rgb is not None:
    process_image(rgb, model)

st.divider()
st.caption(
    "Prototype limitations: touching characters, cursive handwriting, "
    "strongly tilted text, and complex page layouts may reduce recognition quality.")
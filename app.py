import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as res_preprocess
from PIL import Image
from datetime import datetime
from io import BytesIO

from segmentation import (
    build_segmentation_overlay,
    load_segmentation_model,
    predict_tumor_mask,
)

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Lightweight Dual-Transfer Ensemble for Brain Tumor MRI Classification", page_icon="🧠", layout="wide")

# -------------------------------
# PREMIUM CSS 🔥
# -------------------------------
st.markdown("""
<style>
:root {
    --bg-1: #0f172a;
    --bg-2: #020617;
    --card-bg: rgba(15, 23, 42, 0.55);
    --card-border: rgba(148, 163, 184, 0.22);
    --accent: #7c3aed;
    --accent-2: #22d3ee;
    --text-main: #e2e8f0;
    --text-muted: #94a3b8;
}

.main-title {
    font-size: 2.7rem;
    font-weight: 800;
    text-align: center;
    margin-bottom: 0.2rem;
    background: linear-gradient(90deg, #c4b5fd, #67e8f9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    text-align: center;
    color: var(--text-muted);
    margin-bottom: 1.5rem;
    font-size: 1.05rem;
}

.card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 18px;
    padding: 1rem 1rem 0.6rem 1rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 28px rgba(2, 6, 23, 0.35);
}

[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at top right, #0b2b52 0%, #0b1020 45%, #030712 100%);
    color: var(--text-main);
}

[data-testid="stSidebar"] {
    background: rgba(2, 6, 23, 0.92);
    border-right: 1px solid rgba(148, 163, 184, 0.2);
}

div[data-testid="metric-container"] {
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(148, 163, 184, 0.2);
    padding: 0.8rem;
    border-radius: 12px;
}

button[kind="primary"] {
    background: linear-gradient(90deg, var(--accent), var(--accent-2)) !important;
    border-radius: 10px !important;
    border: 0 !important;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# LOAD MODELS
# -------------------------------
@st.cache_resource
def load_models():
    eff = load_model("efficientnet_model.keras")
    res = load_model("resnet50_model.keras")
    seg = load_segmentation_model()
    return eff, res, seg

eff_model, res_model, seg_model = load_models()
CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# -------------------------------
# HEADER
# -------------------------------
st.markdown('<div class="main-title">🧠 NeuroScan Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered Brain Tumor Detection System</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Settings")
    eff_weight = st.slider("EfficientNet weight", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
    res_weight = 1.0 - eff_weight
    st.caption(f"ResNet50 weight auto-set to `{res_weight:.2f}`")

    show_segmentation = st.toggle("Show Segmentation Overlay", value=True)
    show_top2 = st.toggle("Show top-2 predictions", value=True)

    st.markdown("---")
    st.markdown("### Segmentation Controls")
    seg_threshold = st.slider("Mask threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
    overlay_alpha = st.slider("Overlay opacity", min_value=0.10, max_value=0.85, value=0.45, step=0.05)
    show_contour = st.toggle("Show contour", value=True)
    contour_thickness = st.slider("Contour thickness", min_value=1, max_value=6, value=2, step=1)
    view_mode = st.radio("View mode", options=["Overlay", "Mask only"], horizontal=True)
    st.markdown("---")
    st.markdown("### About")
    st.caption("Upload an MRI image, run inference, and visualize tumor segmentation.")

# -------------------------------
# FILE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader("Upload MRI Scan", type=["jpg", "png", "jpeg"])

if uploaded_file:
    raw_image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card"><h4>🖼️ Input MRI</h4></div>', unsafe_allow_html=True)
        st.image(raw_image, use_container_width=True)

    if st.button("🚀 Run Analysis"):
        with st.spinner("Analyzing MRI..."):

            # PREPROCESS
            resized = raw_image.resize((224, 224))
            img_array = img_to_array(resized)
            img_batch = np.expand_dims(img_array, axis=0)

            # PREDICTION
            eff_pred = eff_model.predict(eff_preprocess(img_batch.copy()))
            res_pred = res_model.predict(res_preprocess(img_batch.copy()))

            final_pred = (eff_pred * eff_weight) + (res_pred * res_weight)

            idx = np.argmax(final_pred[0])
            confidence = float(final_pred[0][idx])

            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Diagnosis", CLASSES[idx])
            with m2:
                st.metric("Confidence", f"{confidence*100:.2f}%")
            with m3:
                st.metric("Image size", f"{raw_image.size[0]} x {raw_image.size[1]}")

            # PROGRESS BARS
            st.markdown("### 📊 Class Probabilities")
            for i, p in enumerate(final_pred[0]):
                st.progress(float(p), text=f"{CLASSES[i]} - {p*100:.1f}%")

            if show_top2:
                top2 = np.argsort(final_pred[0])[::-1][:2]
                st.caption(
                    f"Top-2: {CLASSES[top2[0]]} ({final_pred[0][top2[0]]*100:.1f}%), "
                    f"{CLASSES[top2[1]]} ({final_pred[0][top2[1]]*100:.1f}%)"
                )

            with col2:
                st.markdown('<div class="card"><h4>🎯 Visual Explanations</h4></div>', unsafe_allow_html=True)
                if show_segmentation:
                    try:
                        image_rgb, seg_mask = predict_tumor_mask(
                            raw_image,
                            seg_model=seg_model,
                            threshold=float(seg_threshold),
                        )
                        seg_overlay, area_percent = build_segmentation_overlay(
                            image_rgb,
                            seg_mask,
                            alpha=float(overlay_alpha),
                            show_contour=bool(show_contour),
                            contour_thickness=int(contour_thickness),
                        )

                        if view_mode == "Mask only":
                            mask_vis = (seg_mask.astype(np.uint8) * 255)
                            st.image(mask_vis, use_container_width=True)
                        else:
                            st.image(seg_overlay, use_container_width=True)
                        st.caption(f"Tumor segmentation overlay. Estimated tumor area: {area_percent:.2f}% of image.")
                        if seg_model is None:
                            st.info(
                                "Using fallback segmentation pipeline (no `tumor_segmentation_model.keras` found). "
                                "Add a trained segmentation model for best clinical-quality masks."
                            )

                        dl_col1, dl_col2 = st.columns(2)
                        with dl_col1:
                            mask_png = Image.fromarray((seg_mask.astype(np.uint8) * 255))
                            buf = BytesIO()
                            mask_png.save(buf, format="PNG")
                            st.download_button(
                                label="📥 Download mask (PNG)",
                                data=buf.getvalue(),
                                file_name="tumor_mask.png",
                                mime="image/png",
                            )
                        with dl_col2:
                            overlay_png = Image.fromarray(seg_overlay)
                            buf2 = BytesIO()
                            overlay_png.save(buf2, format="PNG")
                            st.download_button(
                                label="📥 Download overlay (PNG)",
                                data=buf2.getvalue(),
                                file_name="tumor_overlay.png",
                                mime="image/png",
                            )
                    except Exception as exc:
                        st.error(f"Segmentation failed: {exc}")
                else:
                    st.info("Segmentation view is disabled in settings.")

            # -------------------------------
            # DOWNLOAD REPORT
            # -------------------------------
            st.markdown("### 📄 Download Report")

            report = f"""
NeuroScan Pro Report
---------------------
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Prediction: {CLASSES[idx]}
Confidence: {confidence*100:.2f}%
EfficientNet Weight: {eff_weight:.2f}
ResNet50 Weight: {res_weight:.2f}

Class Breakdown:
"""
            for i, p in enumerate(final_pred[0]):
                report += f"{CLASSES[i]}: {p*100:.2f}%\n"

            st.download_button(
                label="📥 Download Report",
                data=report,
                file_name="neuroscan_report.txt"
            )
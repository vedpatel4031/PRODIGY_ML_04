# ============================================================
# Streamlit Web App — Upload an image and predict gesture
# File: streamlit_app.py
# Run: streamlit run streamlit_app.py
# ============================================================

import streamlit as st
import numpy as np
import pickle
from PIL import Image
from tensorflow.keras.models import load_model

# ── Load model & encoder (cached so they load only once) ────
@st.cache_resource
def load_resources():
    model = load_model("models/best_model.keras")
    with open("models/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return model, le

model, le  = load_resources()
class_names = list(le.classes_)

# ── Page config ─────────────────────────────────────────────
st.set_page_config(page_title="Hand Gesture Recognition", page_icon="🖐️")
st.title("🖐️ Hand Gesture Recognition")
st.write("Upload a grayscale hand gesture image and the model will classify it.")

st.sidebar.header("About")
st.sidebar.write(
    "This app uses a CNN trained on the **LeapGestRecog** dataset "
    "to recognise 10 hand gestures."
)
st.sidebar.write(f"**Classes:** {', '.join(class_names)}")

# ── File uploader ────────────────────────────────────────────
uploaded = st.file_uploader("Choose an image …", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    col1, col2 = st.columns(2)

    with col1:
        img = Image.open(uploaded).convert("L")
        st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_resized = img.resize((64, 64))
    arr  = np.array(img_resized, dtype=np.float32) / 255.0
    arr  = arr.reshape(1, 64, 64, 1)
    preds = model.predict(arr, verbose=0)[0]

    top3 = np.argsort(preds)[::-1][:3]

    with col2:
        st.subheader("Prediction Results")
        for rank, idx in enumerate(top3):
            label = class_names[idx]
            conf  = float(preds[idx])
            emoji = "🥇" if rank == 0 else "🥈" if rank == 1 else "🥉"
            st.write(f"{emoji} **{label}** — `{conf*100:.1f}%`")
            st.progress(conf)

    st.success(f"Predicted gesture: **{class_names[top3[0]]}** "
               f"({preds[top3[0]]*100:.1f}% confidence)")

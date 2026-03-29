import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load Model
model = tf.keras.models.load_model("eye_disease_model.h5")

class_names = [
    "Cataract",
    "Diabetic Retinopathy",
    "Glaucoma",
    "Normal Eye"
]

st.set_page_config(page_title="Eye Disease Prediction", layout="centered")

st.title("👁 Eye Disease Prediction System")
st.write("Upload a retinal eye image to detect the disease and estimated severity")

# ---- Severity Function (Confidence-Based) ----
def get_severity(confidence, disease):
    if disease == "Normal Eye":
        return "No Disease"

    if confidence < 0.70:
        return "Mild"
    elif confidence < 0.85:
        return "Moderate"
    else:
        return "Severe"

# Upload
uploaded_file = st.file_uploader(
    "Upload Eye Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((224, 224))

    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    with st.spinner("Analyzing image..."):
        prediction = model.predict(img_array)

    confidence = float(np.max(prediction))
    predicted_class = class_names[np.argmax(prediction)]

    # ---- Get Severity ----
    severity = get_severity(confidence, predicted_class)

    # ---- Output ----
    st.success(f"🩺 Prediction: **{predicted_class}**")

    if predicted_class == "Normal Eye":
        st.success("✅ Eye is Healthy")
    else:
        st.warning(f"⚠️ Severity Level (Estimated): **{severity}**")

    st.info(f"📊 Confidence: **{confidence*100:.2f}%**")

    # Progress bar
    st.progress(confidence)

    # Report Section
    st.markdown("---")
    st.markdown("### 📄 Report Summary")

    st.write(f"""
    **Disease Detected:** {predicted_class}  
    **Estimated Severity:** {severity}  
    **Model Confidence:** {confidence*100:.2f}%  

    """)
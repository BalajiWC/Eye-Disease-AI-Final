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
st.write("Upload a retinal eye image to detect the disease")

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

    prediction = model.predict(img_array)
    confidence = np.max(prediction) * 100
    predicted_class = class_names[np.argmax(prediction)]

    st.success(f"🩺 Prediction: **{predicted_class}**")
    st.info(f"📊 Confidence: **{confidence:.2f}%**")

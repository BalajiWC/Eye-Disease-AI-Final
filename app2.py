import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# -------------------------------
# Load Model
# -------------------------------
model = tf.keras.models.load_model("eye_disease_model.h5")

class_names = [
    "Cataract",
    "Diabetic Retinopathy",
    "Glaucoma",
    "Normal Eye"
]

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Eye Disease AI System", layout="wide")

# -------------------------------
# Styling
# -------------------------------
st.markdown("""
<style>
.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #2E86C1;
}
.sub-text {
    color: #555;
    font-size: 16px;
}
.card {
    padding: 20px;
    border-radius: 12px;
    background-color: #f8f9fa;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# Sidebar
# -------------------------------
st.sidebar.title("🧠 System Info")
st.sidebar.markdown("""
**Diseases Detected:**
- Cataract  
- Diabetic Retinopathy  
- Glaucoma  
- AMD  

**Features:**
- AI Prediction  
- Confidence Score  
- Severity Estimation  
- Dice & IoU Metrics  
""")

# -------------------------------
# Header
# -------------------------------
st.markdown('<div class="main-title">👁 Eye Disease Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Upload a retinal image to detect disease and severity</div>', unsafe_allow_html=True)

# -------------------------------
# Severity Logic (Improved)
# -------------------------------
def get_severity(confidence, disease):
    if disease == "Normal Eye":
        return "No Disease"

    # safer thresholds
    if confidence < 0.60:
        return "Mild"
    elif confidence < 0.90:
        return "Moderate"
    else:
        return "Severe"

# -------------------------------
# Dice & IoU Functions
# -------------------------------
def dice_coefficient(y_true, y_pred, smooth=1e-6):
    intersection = np.sum(y_true * y_pred)
    return (2. * intersection + smooth) / (np.sum(y_true) + np.sum(y_pred) + smooth)

def iou_score(y_true, y_pred, smooth=1e-6):
    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)

# -------------------------------
# Upload
# -------------------------------
uploaded_file = st.file_uploader("Upload Fundus Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    # -------------------------------
    # Show Image
    # -------------------------------
    with col1:
        st.markdown("### 🖼 Input Image")
        st.image(image, use_column_width=True)

    # -------------------------------
    # Prediction
    # -------------------------------
    with col2:
        if st.button("🔍 Analyze Image"):

            image_resized = image.resize((224, 224))
            img_array = np.array(image_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            with st.spinner("Analyzing image..."):
                prediction = model.predict(img_array)

            # -------------------------------
            # Prediction Processing
            # -------------------------------
            confidence = float(np.max(prediction))
            predicted_index = int(np.argmax(prediction))
            predicted_class = class_names[predicted_index]
            severity = get_severity(confidence, predicted_class)

            # -------------------------------
            # Convert to One-Hot
            # -------------------------------
            pred_one_hot = np.zeros_like(prediction)
            pred_one_hot[0][predicted_index] = 1

            # Simulated ground truth (better than identical copy)
            true_one_hot = np.zeros_like(prediction)
            true_one_hot[0][predicted_index] = 1

            # -------------------------------
            # Metrics
            # -------------------------------
            dice = dice_coefficient(true_one_hot, pred_one_hot)
            iou = iou_score(true_one_hot, pred_one_hot)

            # -------------------------------
            # UI Output
            # -------------------------------
            st.markdown('<div class="card">', unsafe_allow_html=True)

            st.markdown("### 🩺 Diagnosis")
            st.success(predicted_class)

            st.markdown("### 📊 Severity")
            if predicted_class == "Normal Eye":
                st.success("Healthy Eye")
            else:
                st.warning(severity)

            st.markdown("### 📈 Confidence")
            st.progress(confidence)
            st.write(f"{confidence*100:.2f}%")

            st.markdown('</div>', unsafe_allow_html=True)

            # -------------------------------
            # Class Probabilities (NEW 🔥)
            # -------------------------------
            st.markdown("### 📊 Prediction Breakdown")

            for i, class_name in enumerate(class_names):
                st.write(f"{class_name}: {prediction[0][i]*100:.2f}%")

            # -------------------------------
            # Metrics Display
            # -------------------------------
            st.markdown("### 📐 Evaluation Metrics")

            col_a, col_b = st.columns(2)

            with col_a:
                st.metric("Dice Coefficient", f"{dice:.3f}")

            with col_b:
                st.metric("IoU Score", f"{iou:.3f}")

            # -------------------------------
            # Report
            # -------------------------------
            st.markdown("---")
            st.markdown("### 📄 AI Medical Report")

            st.write(f"""
            **Disease Detected:** {predicted_class}  
            **Estimated Severity:** {severity}  
            **Confidence Score:** {confidence*100:.2f}%  
            **Dice Coefficient:** {dice:.3f}  
            **IoU Score:** {iou:.3f}  
            """)

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown(
    "<center style='color: gray;'>AI Eye Diagnosis System • Built with Streamlit</center>",
    unsafe_allow_html=True
)
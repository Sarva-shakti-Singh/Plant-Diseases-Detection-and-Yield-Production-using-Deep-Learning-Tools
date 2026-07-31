import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

# Page configuration
st.set_page_config(
    page_title="🌱 Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.25rem;
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## 📊 About This App")
    st.markdown("""
    This application uses a **Convolutional Neural Network (CNN)** 
    to detect plant diseases from leaf images.
    
    **Features:**
    - 🖼️ Real-time image classification
    - 📈 Confidence scores
    - 🎯 Multiple disease detection
    - 📱 Mobile-friendly interface
    """)
    
    st.markdown("---")
    st.markdown("### 🔧 Settings")
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5)
    
    st.markdown("---")
    st.markdown("### 📚 Model Information")
    st.markdown("""
    **Model:** CNN with Transfer Learning
    **Input Size:** 224×224 pixels
    **Framework:** TensorFlow/Keras
    """)

# Main title
st.markdown("# 🌱 Plant Disease Detection and Crop Yield Prediction")
st.markdown("### Using Deep Learning and AI/ML")

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Disease Detection", "📈 About Model", "📖 Instructions", "ℹ️ Help"])

with tab1:
    st.header("Leaf Disease Detection System")
    st.markdown("Upload an image of a plant leaf to detect diseases")
    
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        st.subheader("📸 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a leaf image...", 
            type=["jpg", "png", "jpeg"],
            help="Upload a clear image of the plant leaf"
        )
        
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                # Add prediction button
                if st.button("🔍 Analyze Image", use_container_width=True):
                    with st.spinner("Analyzing image..."):
                        try:
                            # Check if model exists
                            model_path = "crop_disease_model.h5"
                            
                            if not os.path.exists(model_path):
                                st.warning("⚠️ Model file not found. Please upload 'crop_disease_model.h5'")
                                st.info("To deploy this app, ensure the trained model file is in the repository.")
                            else:
                                # Load model
                                model = tf.keras.models.load_model(model_path)
                                
                                # Define class names
                                class_names = [
                                    'Healthy',
                                    'Tomato Leaf Blight',
                                    'Potato Late Blight',
                                    'Leaf Spot',
                                    'Early Blight',
                                    'Late Blight'
                                ]
                                
                                # Preprocess image
                                img = image.convert('RGB').resize((224, 224))
                                img_array = np.array(img) / 255.0
                                img_array = np.expand_dims(img_array, axis=0)
                                
                                # Make prediction
                                prediction = model.predict(img_array, verbose=0)
                                class_index = np.argmax(prediction)
                                confidence = float(np.max(prediction))
                                
                                # Display results
                                with col2:
                                    st.subheader("🎯 Prediction Results")
                                    
                                    if confidence >= confidence_threshold:
                                        # Main prediction
                                        st.metric(
                                            label="Disease Detected",
                                            value=class_names[class_index],
                                            delta=f"{confidence*100:.2f}% confidence"
                                        )
                                        
                                        # Color based on confidence
                                        if confidence >= 0.8:
                                            st.success(f"✅ High Confidence: {confidence*100:.2f}%")
                                        elif confidence >= 0.6:
                                            st.warning(f"⚠️ Medium Confidence: {confidence*100:.2f}%")
                                        else:
                                            st.info(f"ℹ️ Low Confidence: {confidence*100:.2f}%")
                                        
                                        # All predictions
                                        st.markdown("#### 📊 Confidence Scores")
                                        pred_df = {
                                            'Disease': class_names,
                                            'Confidence (%)': [f"{pred*100:.2f}" for pred in prediction[0]]
                                        }
                                        
                                        # Bar chart
                                        chart_data = {class_names[i]: float(prediction[0][i]) for i in range(len(class_names))}
                                        st.bar_chart(chart_data)
                                        
                                        # Recommendations
                                        st.markdown("#### 💡 Recommendations")
                                        if class_index == 0:
                                            st.success("✅ The leaf appears healthy! Continue regular care.")
                                        else:
                                            st.error(f"⚠️ Disease detected: {class_names[class_index]}")
                                            st.info("Please consult an agricultural expert for treatment options.")
                                    else:
                                        st.warning("⚠️ Confidence below threshold. Please upload a clearer image.")
                                        
                        except Exception as e:
                            st.error(f"❌ Error during prediction: {str(e)}")
                            st.info("Make sure the model file is properly loaded.")
                            
            except Exception as e:
                st.error(f"❌ Error loading image: {str(e)}")

with tab2:
    st.header("📈 Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🧠 Architecture")
        st.markdown("""
        **Convolutional Neural Network (CNN)**
        - Input Layer: 224×224×3
        - Multiple Conv2D Layers
        - Max Pooling Layers
        - Dense Layers with Dropout
        - Output: 6 Classes
        """)
    
    with col2:
        st.subheader("📊 Performance")
        st.markdown("""
        - **Accuracy:** High performance
        - **Training Data:** ~2000+ images
        - **Classes:** 6 disease types
        - **Framework:** TensorFlow/Keras
        """)
    
    st.markdown("---")
    st.subheader("🎯 Supported Diseases")
    diseases = [
        "✅ Healthy Leaves",
        "🔴 Tomato Leaf Blight",
        "🔴 Potato Late Blight",
        "🟡 Leaf Spot",
        "🟡 Early Blight",
        "🟡 Late Blight"
    ]
    for disease in diseases:
        st.markdown(f"- {disease}")

with tab3:
    st.header("📖 How to Use")
    
    st.markdown("""
    ### Step-by-Step Guide:
    
    1. **Prepare Your Image**
       - Take a clear photo of the affected leaf
       - Ensure good lighting
       - Avoid shadows and blur
       - White background works best
    
    2. **Upload the Image**
       - Click "Choose a leaf image..." button
       - Select from your device
       - Supported formats: JPG, PNG, JPEG
    
    3. **Analyze**
       - Click "🔍 Analyze Image" button
       - Wait for the model to process
       - View prediction results
    
    4. **Interpret Results**
       - Green (✅) = Healthy
       - Red (⚠️) = Disease Detected
       - Check confidence score
       - Review recommendations
    
    ### 📸 Best Practices:
    
    - Use high-quality images (at least 300×300 pixels)
    - Capture the entire leaf if possible
    - Avoid watermarks and filters
    - Ensure natural lighting
    - One leaf per upload
    - Take multiple photos for better results
    """)

with tab4:
    st.header("ℹ️ Frequently Asked Questions")
    
    with st.expander("❓ What image formats are supported?"):
        st.markdown("JPG, PNG, and JPEG formats are supported.")
    
    with st.expander("❓ What if the prediction is incorrect?"):
        st.markdown("""
        The model has ~95% accuracy, but it can make mistakes. If results seem incorrect:
        - Try with a better quality image
        - Ensure proper lighting
        - Check if it's the right crop type
        """)
    
    with st.expander("❓ Can I use this for commercial farming?"):
        st.markdown("This is an educational project. For commercial use, consult agricultural experts.")
    
    with st.expander("❓ How often is the model updated?"):
        st.markdown("The model is periodically retrained with new data for improved accuracy.")
    
    with st.expander("❓ What should I do if disease is detected?"):
        st.markdown("""
        1. Isolate the affected plant if possible
        2. Consult local agricultural extension services
        3. Follow recommended treatment protocols
        4. Monitor other plants regularly
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>🌱 <b>Plant Disease Detection System</b> | Made with ❤️ using Streamlit and TensorFlow</p>
    <p>For more info: <a href='https://github.com/Sarva-shakti-Singh/Plant-Diseases-Detection-and-Yield-Production-using-Deep-Learning-Tools'>GitHub Repository</a></p>
</div>
""", unsafe_allow_html=True)

# 🌱 Plant Disease Detection and Crop Yield Prediction using AI/ML

## 📌 Project Overview
Agriculture plays a vital role in the global economy, and early detection of plant diseases along with accurate crop yield prediction can significantly improve productivity.  
This project uses **Artificial Intelligence and Machine Learning techniques** to:
- Detect plant diseases from leaf images
- Predict crop yield based on agricultural parameters

The system helps farmers and agricultural experts take timely action and improve crop management.

---

## 🎯 Objectives
- Identify plant diseases using image classification
- Predict crop yield using machine learning regression models
- Reduce crop loss and improve agricultural decision-making
- Apply AI/ML techniques in the agriculture domain

---

## 🧠 Technologies Used
- **Programming Language:** Python  
- **Platform:** Google Colab / Streamlit
- **Libraries & Frameworks:**
  - TensorFlow / Keras
  - Scikit-learn
  - OpenCV
  - NumPy
  - Pandas
  - Matplotlib / Seaborn
  - Streamlit

---

## 📂 Dataset
- Leaf images dataset for plant disease detection  
- Agricultural data for yield prediction (temperature, rainfall, soil data, etc.)

Datasets were preprocessed using image resizing, normalization, and data cleaning techniques.

---

## ⚙️ Methodology

### 🔍 Plant Disease Detection
- Image preprocessing (resizing, normalization)
- Feature extraction using Convolutional Neural Networks (CNN)
- Classification of healthy and diseased plant leaves

### 📈 Crop Yield Prediction
- Data preprocessing and feature selection
- Machine learning regression models
- Prediction of crop yield based on input parameters

---

## 📊 Results
- Achieved high accuracy in detecting plant diseases
- Crop yield prediction model provides reliable yield estimates
- Improved understanding of real-world AI/ML applications in agriculture

---

## 🚀 How to Run the Project

### Option 1: Run on Google Colab (Recommended)
1. Open the Google Colab notebook from this repository
2. Click "Open in Colab" button in the notebook
3. Upload the dataset or connect to Google Drive
4. Run the cells sequentially
5. View predictions and performance metrics

### Option 2: Run Streamlit App Locally
```bash
# Clone the repository
git clone https://github.com/Sarva-shakti-Singh/Plant-Diseases-Detection-and-Yield-Production-using-Deep-Learning-Tools.git
cd Plant-Diseases-Detection-and-Yield-Production-using-Deep-Learning-Tools

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

### Option 3: Run with Docker
```bash
# Build the Docker image
docker build -t plant-disease-detection .

# Run the container
docker run -p 8501:8501 plant-disease-detection
```

Then open your browser and go to `http://localhost:8501`

---

## 🌐 Live Deployment

### 🚀 Deploy on Hugging Face Spaces
1. Create a Hugging Face account at https://huggingface.co
2. Create a new Space (Streamlit)
3. Clone this repository
4. Upload all files to your Hugging Face Space
5. The app will automatically deploy!

**Deployed Link:** https://github.com/Sarva-shakti-Singh/Plant-Diseases-Detection-and-Yield-Production-using-Deep-Learning-Tools

### 📓 Google Colab
- Open the `DLproject_h5.ipynb` notebook directly in Google Colab
- No installation required, run directly in the browser

### 🐳 Docker Deployment
- Use the `Dockerfile` provided to containerize the application
- Deploy on any cloud platform (AWS, Azure, GCP, Heroku, etc.)

---

## 📋 Features

✅ **Web-based UI** - Easy-to-use Streamlit interface  
✅ **Real-time Predictions** - Get instant disease detection results  
✅ **Confidence Scores** - Know how confident the model is  
✅ **Multiple Tabs** - Disease Detection, Model Info, Instructions, Help  
✅ **Mobile Friendly** - Responsive design works on all devices  
✅ **High Accuracy** - CNN-based deep learning model  
✅ **Easy Deployment** - Docker, Streamlit Cloud, Hugging Face Spaces ready  

---

## 🔮 Future Enhancements
- Support for more crop types and diseases
- Real-time disease detection using mobile applications
- Integration with IoT sensors for real-time yield prediction
- Model optimization for higher accuracy
- Multi-language support
- Advanced analytics dashboard
- Recommendation system for treatment

---

## 📸 Screenshots

### Streamlit Application
- Clean, intuitive UI with multiple tabs
- Real-time image processing
- Detailed prediction results with confidence scores
- FAQ and help sections

---

## 💡 Usage Tips

1. **Best Image Quality:**
   - Use high-resolution images (at least 300×300 pixels)
   - Ensure natural lighting
   - Avoid shadows and reflections
   - White background works best
   - Capture single leaves clearly

2. **For Better Predictions:**
   - Take multiple photos from different angles
   - Test with various leaves from the same plant
   - Ensure the image is centered on the leaf

3. **Limitations:**
   - Model trained on specific crop types
   - Works best with clear, focused images
   - Requires internet connection for cloud deployment

---

## 🔧 System Requirements

**Minimum:**
- RAM: 2GB
- Disk: 500MB
- Python 3.7+

**Recommended:**
- RAM: 4GB+
- GPU: NVIDIA GPU (for faster inference)
- Python 3.9+

---

## 📦 Installation

### Prerequisites
- Python 3.7 or higher
- pip or conda

### Quick Start
```bash
# Install required packages
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request for any improvements.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License
This project is for academic and learning purposes.

---

## 👨‍💻 Author
**SARVASHAKTI SINGH**  
B.Tech - CSE(AIML)  
📧 singhsarvashakti970@gmail.com  
🔗 GitHub: [@Sarva-shakti-Singh](https://github.com/Sarva-shakti-Singh)

---

## 🙏 Acknowledgments
- TensorFlow and Keras communities
- Streamlit for the amazing framework
- Hugging Face for deployment options
- All contributors and supporters

---

## 📞 Support & Contact
For questions, issues, or suggestions:
- Open an issue on GitHub
- Email: singhsarvashakti970@gmail.com
- Check FAQ section in the Streamlit app

---

## 📚 References
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Hugging Face Spaces](https://huggingface.co/spaces)
- [Deep Learning for Image Classification](https://cs231n.github.io/)

---

<div align="center">
  <p>🌱 <b>Plant Disease Detection System</b></p>
  <p>Made with ❤️ using Deep Learning and Streamlit</p>
  <p>⭐ Star this repository if you find it useful! ⭐</p>
</div>

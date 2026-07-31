# 🚀 Deployment Guide

This guide provides step-by-step instructions for deploying the Plant Disease Detection app on various cloud platforms.

---

## 🤗 Deploy on Hugging Face Spaces (Recommended)

### Why Hugging Face Spaces?
- ✅ Free hosting for ML/AI projects
- ✅ Perfect for Streamlit apps
- ✅ Easy integration with GitHub
- ✅ Automatic deployment on push
- ✅ Community support

### Step-by-Step Deployment:

1. **Create a Hugging Face Account**
   - Go to https://huggingface.co
   - Sign up or login
   - Create an API token in Settings

2. **Create a New Space**
   - Click "New Space"
   - Name: `Plant-Disease-Detection`
   - License: Open RAIL
   - Space SDK: **Streamlit**
   - Visibility: Public

3. **Connect to GitHub**
   - Link your GitHub repository
   - Or manually upload files:
     - `app.py`
     - `requirements.txt`
     - `.streamlit/config.toml`
     - `Dockerfile` (optional)

4. **Upload Files**
   ```
   Project Structure:
   ├── app.py
   ├── requirements.txt
   ├── streamlit_app.py
   ├── .streamlit/
   │   └── config.toml
   └── README.md
   ```

5. **Deploy**
   - Hugging Face automatically detects Streamlit app
   - Space builds and deploys automatically
   - Access your app at: `https://huggingface.co/spaces/YOUR_USERNAME/Plant-Disease-Detection`

### Model File Setup
⚠️ **Important:** Upload your trained model file to the space:
- Upload `crop_disease_model.h5` to the root directory
- Alternative: Use Git LFS for large files

**Command to enable Git LFS:**
```bash
git lfs install
git lfs track "*.h5"
git add .gitattributes
git commit -m "Enable Git LFS for model files"
```

---

## 🐳 Deploy with Docker

### Local Testing with Docker

```bash
# Build the image
docker build -t plant-disease-detection:latest .

# Run locally
docker run -p 8501:8501 plant-disease-detection:latest

# Access at http://localhost:8501
```

### Deploy to Docker Hub

```bash
# Login to Docker Hub
docker login

# Tag your image
docker tag plant-disease-detection:latest YOUR_USERNAME/plant-disease-detection:latest

# Push to Docker Hub
docker push YOUR_USERNAME/plant-disease-detection:latest
```

### Deploy to Cloud Platforms

#### **AWS (Elastic Container Service)**
```bash
# Create ECR repository
aws ecr create-repository --repository-name plant-disease-detection

# Push to ECR
docker tag plant-disease-detection:latest YOUR_ACCOUNT_ID.dkr.ecr.REGION.amazonaws.com/plant-disease-detection:latest
docker push YOUR_ACCOUNT_ID.dkr.ecr.REGION.amazonaws.com/plant-disease-detection:latest

# Deploy using ECS or EC2
```

#### **Google Cloud Run**
```bash
# Authenticate
gcloud auth login

# Build and push
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/plant-disease-detection

# Deploy
gcloud run deploy plant-disease-detection \
  --image gcr.io/YOUR_PROJECT_ID/plant-disease-detection \
  --platform managed \
  --region us-central1 \
  --memory 2Gi \
  --allow-unauthenticated
```

#### **Azure Container Instances**
```bash
# Build and push to Azure Container Registry
az acr build --registry YOUR_REGISTRY --image plant-disease-detection:latest .

# Deploy
az container create \
  --resource-group myResourceGroup \
  --name plant-disease-app \
  --image YOUR_REGISTRY.azurecr.io/plant-disease-detection:latest \
  --cpu 2 --memory 2 \
  --ports 8501 \
  --environment-variables STREAMLIT_SERVER_PORT=8501
```

---

## ☁️ Deploy on Heroku (Legacy - No Free Tier)

### Using Git
```bash
# Install Heroku CLI
# Login
heroku login

# Create app
heroku create plant-disease-detection

# Add buildpack for Python
heroku buildpacks:add heroku/python

# Deploy
git push heroku main

# View logs
heroku logs --tail
```

---

## 🌩️ Deploy on AWS EC2

### Setup Steps

1. **Launch EC2 Instance**
   - Instance type: t3.medium (or larger)
   - OS: Ubuntu 20.04 LTS
   - Storage: 20GB
   - Security Group: Allow ports 22, 80, 443, 8501

2. **SSH into Instance**
   ```bash
   ssh -i your-key.pem ubuntu@your-instance-ip
   ```

3. **Install Dependencies**
   ```bash
   sudo apt-get update
   sudo apt-get install -y python3-pip python3-dev
   pip3 install --upgrade pip
   ```

4. **Clone Repository**
   ```bash
   git clone https://github.com/Sarva-shakti-Singh/Plant-Diseases-Detection-and-Yield-Production-using-Deep-Learning-Tools.git
   cd Plant-Diseases-Detection-and-Yield-Production-using-Deep-Learning-Tools
   ```

5. **Install Requirements**
   ```bash
   pip3 install -r requirements.txt
   ```

6. **Run Streamlit**
   ```bash
   streamlit run app.py --server.port=8501 --server.address=0.0.0.0
   ```

7. **Setup Nginx Reverse Proxy** (Optional)
   ```bash
   sudo apt-get install -y nginx
   # Configure Nginx to forward requests to Streamlit
   ```

8. **Use Systemd Service** (For auto-restart)
   Create `/etc/systemd/system/streamlit.service`:
   ```ini
   [Unit]
   Description=Streamlit App
   After=network.target

   [Service]
   Type=simple
   User=ubuntu
   WorkingDirectory=/home/ubuntu/Plant-Diseases-Detection-and-Yield-Production-using-Deep-Learning-Tools
   ExecStart=/usr/bin/python3 -m streamlit run app.py --server.port=8501
   Restart=always

   [Install]
   WantedBy=multi-user.target
   ```

   Then:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable streamlit
   sudo systemctl start streamlit
   ```

---

## 📋 Deployment Checklist

Before deploying, ensure:

- [ ] `requirements.txt` has all dependencies
- [ ] `crop_disease_model.h5` is included
- [ ] `.streamlit/config.toml` is configured
- [ ] `Dockerfile` is tested locally
- [ ] Model predictions work correctly
- [ ] No hardcoded paths or credentials
- [ ] Environment variables are set properly
- [ ] README has deployment link

---

## 🔗 Environment Variables

Set these on your deployment platform:

```bash
TF_CPP_MIN_LOG_LEVEL=2  # Suppress TensorFlow warnings
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_HEADLESS=true
```

---

## 📊 Monitoring & Maintenance

### Hugging Face Spaces
- Monitor in Space settings
- Check logs for errors
- Update by pushing to GitHub

### AWS/GCP/Azure
- Use CloudWatch/Stackdriver for monitoring
- Set up alerts for failures
- Regular backups of model files

### Docker
- Monitor container health
- Set up restart policies
- Regular updates and patching

---

## 🆘 Troubleshooting

### Model File Not Found
- Ensure `crop_disease_model.h5` is in root directory
- Check file permissions
- Verify model path in code

### Out of Memory
- Increase container memory allocation
- Optimize model for inference
- Use smaller input images

### Slow Predictions
- Use GPU instances (if available)
- Optimize model with quantization
- Cache predictions

### Large File Upload Issues
- Use Git LFS for `.h5` files
- Split model into smaller chunks
- Use cloud storage (S3, GCS)

---

## 📞 Support

For deployment issues:
- Check platform documentation
- Review logs carefully
- Open GitHub issues
- Contact: singhsarvashakti970@gmail.com

---

## 🎉 Next Steps After Deployment

1. **Share Your Link**
   - Post on social media
   - Add to portfolio
   - Share in agriculture communities

2. **Monitor Performance**
   - Track user feedback
   - Monitor inference speed
   - Collect usage statistics

3. **Continuous Improvement**
   - Retrain model periodically
   - Add more disease types
   - Improve UI/UX

---

<div align="center">
  <p>✨ Successfully Deployed! ✨</p>
  <p>Share your live app link and help farmers worldwide!</p>
</div>

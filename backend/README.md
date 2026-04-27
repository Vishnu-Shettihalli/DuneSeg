# DuneSeg Backend - Flask Inference API

Flask API for running DeepLabV3+ segmentation inference.

## Local Development

```bash
pip install -r requirements.txt
python app.py
```

Server runs on http://localhost:5000

## Deploy to Render

1. Push code to GitHub
2. Go to https://render.com and sign up/login
3. Click "New +" → "Web Service"
4. Connect your GitHub repository
5. Configure:
   - **Name**: duneseg-backend
   - **Root Directory**: backend
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
6. Click "Create Web Service"
7. Wait for deployment (5-10 minutes)
8. Copy the URL (e.g., https://duneseg-backend.onrender.com)

## Update Frontend

After deploying backend, update frontend to use the new API URL:

```bash
# In project root
echo "VITE_API_URL=https://your-backend-url.onrender.com" > .env
npm run build
firebase deploy
```

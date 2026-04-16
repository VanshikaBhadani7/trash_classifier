# Waste Classifier

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-18+-61dafb.svg)](https://reactjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-ff6f00.svg)](https://www.tensorflow.org/)

An end-to-end web application for classifying waste images into recyclable categories using deep learning. Built with a React frontend, FastAPI backend, and a MobileNetV2 model trained on TensorFlow.

---

## 🚀 Features

- **Image Classification**: Upload images to classify waste into 6 categories: cardboard, glass, metal, paper, plastic, trash.
- **Real-time Prediction**: Instant classification results with confidence probabilities.
- **Web Interface**: User-friendly React-based UI for easy interaction.
- **REST API**: FastAPI-powered backend with automatic Swagger documentation.
- **MobileNetV2 Model**: Efficient deep learning model using transfer learning.
- **Local Deployment**: Runs fully on your machine, no cloud dependency needed.

---

## 🏗️ Architecture

- **Frontend**: React (Vite) web UI for image upload and result display.
- **Backend**: FastAPI inference API that loads and serves the trained TensorFlow model.
- **Model**: MobileNetV2 transfer learning model trained on 6 waste classification classes.

---

## 📁 Project Structure

```text
Waste_classifier/
├── frontend/                     # React (Vite) UI
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.ts
├── backend/                      # FastAPI server
│   ├── app.py                    # Main API application
│   ├── model.py                  # Model loading utilities
│   ├── train_model.py            # Training script
│   ├── requirements.txt
│   └── README.md
├── dataset/                      # Training images (organized by class)
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
├── saved_models/                 # Trained model artifacts
│   ├── MobileNetV2_6class.keras
│   └── MobileNetV2_6class_savedmodel/
├── trash_classifier_MobileNetV2.ipynb  # Training notebook
├── requirements.txt              # Root dependencies
└── README.md
```

---

## 🛠️ Prerequisites

- Python 3.8+
- Node.js 16+
- Git

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/Subue/Waste_classifier.git
cd Waste_classifier
```

### 2. Backend Setup (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn app:app --reload --port 8000
```

- Health Check: `http://127.0.0.1:8000/health`  
- API Documentation (Swagger UI): `http://127.0.0.1:8000/docs`

### 3. Frontend Setup (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

Open the URL shown by Vite (usually `http://localhost:5173`).

---

## 📡 API Endpoints

### `POST /predict`

Upload an image for classification.

- **Request**: `multipart/form-data` with field `file` (image).
- **Response** (example):

```json
{
  "predicted_class": "glass",
  "probabilities": {
    "cardboard": 0.01,
    "glass": 0.73,
    "metal": 0.02,
    "paper": 0.18,
    "plastic": 0.05,
    "trash": 0.01
  }
}
```

### `GET /classes`

Returns the list of supported class labels.

### `GET /health`

Health check endpoint.

---

## 🧠 Model Training

### Option A: Using Jupyter Notebook

1. Open `trash_classifier_MobileNetV2.ipynb`.
2. Run all cells to train the model.
3. Model artifacts are saved to the `saved_models/` directory.

### Option B: Using Python Script

```powershell
cd backend
.\.venv\Scripts\activate
.\.venv\Scripts\python train_model.py
```

---

## 📱 Mobile Access (Same Wi‑Fi)

Run the app on your local network so you can access it from your phone.

### Backend

```powershell
cd backend
.\.venv\Scripts\activate
.\.venv\Scripts\python -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### Frontend

```powershell
cd frontend
npm run dev -- --host 0.0.0.0 --port 5173
```

Find your PC's IP address with:

```powershell
ipconfig
```

Then on your phone (same Wi‑Fi), open:

- Frontend: `http://<PC_IP>:5173`
- API (optional): `http://<PC_IP>:8000`

Ensure Windows Firewall allows inbound access on ports **5173** and **8000** for the **Private** network.

---

## 🔧 Troubleshooting

### PowerShell: `npm.ps1 cannot be loaded because running scripts is disabled`

Use `npm.cmd` instead:

```powershell
npm.cmd install
npm.cmd run dev
```

### Backend: `WinError 10013 ... forbidden by its access permissions`

Port 8000 may be blocked or reserved. Use a different port (e.g., 8001):

```powershell
cd backend
.\.venv\Scripts\python -m uvicorn app:app --reload --port 8001
```

Then point the frontend to the new backend port:

```powershell
cd frontend
set VITE_API_BASE_URL=http://localhost:8001
npm run dev
```

### Model Loading Issues

- Ensure model files exist in the `saved_models/` directory.
- Verify that the paths in `model.py` match the actual model file locations.

---

## 🤝 Contributing

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/amazing-feature`.
3. Commit your changes: `git commit -m "Add amazing feature"`.
4. Push to the branch: `git push origin feature/amazing-feature`.
5. Open a Pull Request.

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- MobileNetV2 model from TensorFlow.
- Waste classification datasets and research work in the community.
- FastAPI and React open-source communities.

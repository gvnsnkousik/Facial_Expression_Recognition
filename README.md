# Facial Emotion Recognition (Flask + React + PyTorch)

This project is a **Facial Emotion Recognition System** built with:

* **Backend**: Flask, PyTorch, OpenCV
* **Frontend**: React, Axios
* **Model**: Pre-trained ResNet18 fine-tuned on the **FER2013 dataset**

It detects emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) from facial images.

---

## 🚀 Features

* Upload a face image via the React frontend.
* Flask API runs inference with a PyTorch ResNet18 model.
* Real-time emotion prediction.
* Training option available using FER2013 dataset.
* Model persistence with `emotion_model.pth` (train once, reuse later).

---

## 🛠️ Tech Stack

* **Frontend**: React, Axios
* **Backend**: Flask, Flask-CORS
* **ML**: PyTorch, Torchvision, OpenCV, Pillow
* **Dataset**: [FER2013 (Kaggle)](https://www.kaggle.com/datasets/deadskull7/fer2013)

---

## 📂 Project Structure

```
emotion-recognition/
│
├── backend/
│   ├── app.py                 # Flask API
│   ├── emotion_model.pth      # Saved trained model (after training)
│   ├── fer2013_train.csv      # Training dataset (if training locally)
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── App.js             # React frontend
│   │   └── ...
│   └── package.json
│
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Backend Setup (Flask + PyTorch)

1. Create and activate a virtual environment:

   ```bash
   python -m venv env
   source env/bin/activate   # Linux/Mac
   .\env\Scripts\activate    # Windows
   ```

2. Install dependencies:

   ```bash
   pip install flask flask-cors torch torchvision opencv-python pillow pandas
   ```

3. Run the Flask server:

   ```bash
   cd backend
   python app.py
   ```

   The server will start at `http://127.0.0.1:5000`.

---

### 2️⃣ Frontend Setup (React)

1. Create React app (if not done already):

   ```bash
   npx create-react-app frontend
   cd frontend
   ```

2. Install Axios:

   ```bash
   npm install axios
   ```

3. Run the React app:

   ```bash
   npm start
   ```

   The frontend will start at `http://localhost:3000`.

---

## 🎯 Usage

1. Open the frontend in your browser (`http://localhost:3000`).
2. Upload a face image (`.jpg`, `.png`, etc.).
3. Click **Submit**.
4. The detected emotion will be displayed on the page.

---

## 🧑‍🏫 Training the Model (Optional)

1. Download the [FER2013 dataset](https://www.kaggle.com/datasets/deadskull7/fer2013).
2. Place `fer2013_train.csv` inside the backend folder.
3. Call the `/train` endpoint:

   ```bash
   curl -X POST http://127.0.0.1:5000/train
   ```
4. The trained model will be saved as `emotion_model.pth`.
5. Next time, the backend will **automatically load `emotion_model.pth`**, no need to retrain.

---

## 🖼️ Emotion Classes

* Angry
* Disgust
* Fear
* Happy
* Sad
* Surprise
* Neutral

---

## 🚀 Deployment

* **Backend**: Can be deployed on **Heroku, AWS, or Render**.
* **Frontend**: Can be deployed on **Vercel or Netlify**.
* Update React’s Axios requests to point to the deployed backend URL.

---

## 📌 Notes

* Train once → Save model → Reuse for predictions.
* Make sure both frontend (`3000`) and backend (`5000`) servers are running.
* Use **CORS** so frontend and backend can communicate.

---

## 📝 License

This project is for educational purposes. You are free to modify and use it.

# model.py

from fer import FER
import cv2

# Initialize the emotion detector
emotion_detector = FER(mtcnn=True)  # Use MTCNN for better face detection

def predict_emotion(frame):
    # frame is a single image from webcam (BGR format)

    # Convert the BGR frame (OpenCV default) to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect emotions in the frame
    results = emotion_detector.detect_emotions(rgb_frame)

    if results:
        # Get the emotions dictionary of the first face detected
        emotions = results[0]["emotions"]
        # Find the emotion with the highest score
        predicted_emotion = max(emotions, key=emotions.get)
        return predicted_emotion
    else:
        return "No Face Detected"
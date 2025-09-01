# camera.py

import cv2
from model import predict_emotion

def gen_frames():
    camera = cv2.VideoCapture(0)  # 0 is usually the default webcam

    if not camera.isOpened():
        raise IOError("Cannot open webcam")

    while True:
        success, frame = camera.read()
        if not success:
            break

        # Predict the emotion for the current frame
        emotion = predict_emotion(frame)

        # Display the emotion on the frame
        cv2.putText(frame, f'Emotion: {emotion}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Encode the frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    camera.release()

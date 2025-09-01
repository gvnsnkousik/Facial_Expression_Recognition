# app.py

from flask import Flask, render_template, Response
from camera import gen_frames

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')  # This will render a basic HTML page

@app.route('/video')
def video():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
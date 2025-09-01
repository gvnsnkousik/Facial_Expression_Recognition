# training/predict_emonet.py

import os
import numpy as np
import tensorflow as tf
import cv2
from tkinter import Tk, filedialog
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Load the trained model
model = tf.keras.models.load_model('saved_models/emonet_model.h5')
# model = tf.keras.models.load_model('saved_models/emonet_model.keras')

# Define class labels
class_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def preprocess_image(img_path):
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f"File not found: {img_path}")

    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Unable to load image: {img_path}")

    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized_img = cv2.resize(gray_img, (48, 48))
    normalized_img = resized_img / 255.0
    processed_img = np.expand_dims(normalized_img, axis=-1)  # (48,48,1)
    processed_img = np.expand_dims(processed_img, axis=0)    # (1,48,48,1)
    return processed_img, img

def plot_with_overlay(img_path, predictions, final_emotion):
    try:
        # Load the original image
        original_img = cv2.imread(img_path)
        original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

        # Prepare the figure
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(original_img_rgb)
        ax.axis('off')  # Hide axes
        
        # Get the top 3 predictions
        top_emotions = predictions[:3]

        # Overlay text
        bbox = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.3", ec="black", fc="white", alpha=0.7)
        ax.add_patch(bbox)

        for i, (emotion, confidence) in enumerate(top_emotions):
            ax.text(0.05, 0.95 - 0.05 * i, f"{emotion.capitalize()}: {confidence * 100:.2f}%",
                    color="black", fontsize=14, ha='left', va='top', weight='bold', transform=ax.transAxes)

        # Final emotion with highest confidence
        ax.text(0.05, 0.10, f"Final Emotion: {final_emotion.capitalize()}",
                color="red", fontsize=16, ha='left', va='top', weight='bold', transform=ax.transAxes)

        # Show the plot
        plt.show()

    except Exception as e:
        print(f"Error: {e}")

def predict_and_display(img_path):
    try:
        processed_img, _ = preprocess_image(img_path)
        predictions = model.predict(processed_img)[0]  # single prediction output

        # Get top 3 predictions
        top_indices = predictions.argsort()[-3:][::-1]
        top_emotions = [(class_labels[i], predictions[i]) for i in top_indices]

        # Get the emotion with the highest confidence
        final_emotion = top_emotions[0][0]  # The top emotion with the highest confidence

        print("\nTop 3 Predictions:")
        for emotion, confidence in top_emotions:
            print(f"  - {emotion.capitalize()}: {confidence * 100:.2f}%")

        print(f"\nFinal Emotion: {final_emotion.capitalize()}")

        # Plot the image with overlays and final emotion
        plot_with_overlay(img_path, top_emotions, final_emotion)

    except Exception as e:
        print(f"Error: {e}")

def pick_image_file():
    root = Tk()
    root.withdraw()  # Hide the root window
    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )
    return file_path

if __name__ == "__main__":
    print("Please select an image file...")
    image_path = pick_image_file()

    if image_path:
        predict_and_display(image_path)
    else:
        print("No file selected. Exiting.")

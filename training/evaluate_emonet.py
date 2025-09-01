# training/evaluate_emonet.py

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

# Load model
model = load_model('saved_models/emonet_model.h5')
# model = load_model('saved_models/emonet_model.keras')

# Prepare validation data
validation_data_path = 'data/test'
validation_datagen = ImageDataGenerator(rescale=1./255)
validation_generator = validation_datagen.flow_from_directory(
    validation_data_path,
    target_size=(48, 48),
    batch_size=64,
    class_mode='categorical',
    shuffle=False,
    color_mode='grayscale'
)

# Evaluate
print("\nEvaluating the model on validation (test) data...")
test_loss, test_accuracy = model.evaluate(validation_generator)
print(f"\nFinal Test Loss: {test_loss:.4f}")
print(f"Final Test Accuracy: {test_accuracy * 100:.2f}%")

# Predict
print("\nPredicting labels...")
Y_pred = model.predict(validation_generator)
y_pred = np.argmax(Y_pred, axis=1)

# Confusion Matrix
print("\nConfusion Matrix:")
true_labels = validation_generator.classes
class_labels = list(validation_generator.class_indices.keys())
cm = confusion_matrix(true_labels, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
disp.plot(cmap=plt.cm.Blues)
plt.xticks(rotation=45)
plt.show()

# Classification Report
print("\nClassification Report:")
print(classification_report(true_labels, y_pred, target_names=class_labels))

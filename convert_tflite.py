import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("isl_landmark_model.keras")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save file
with open("isl_landmark_model.tflite", "wb") as f:
    f.write(tflite_model)

print("🔥 TFLite model saved as isl_landmark_model.tflite")

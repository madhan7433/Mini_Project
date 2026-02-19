import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# ===============================
# Load Data
# ===============================
X = np.load("X.npy")
y = np.load("y.npy")

print("Original X shape:", X.shape)
print("Original y shape:", y.shape)

# ===============================
# Normalize Landmarks (Relative to Wrist)
# ===============================
for i in range(len(X)):
    base_x = X[i][0]
    base_y = X[i][1]
    base_z = X[i][2]

    for j in range(0, 63, 3):
        X[i][j] -= base_x
        X[i][j+1] -= base_y
        X[i][j+2] -= base_z

print("Normalization complete")

# ===============================
# One-hot Encode Labels
# ===============================
y = to_categorical(y)

# ===============================
# Train/Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# Build Model
# ===============================
model = Sequential([
    Dense(128, activation='relu', input_shape=(63,)),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dropout(0.3),

    Dense(y.shape[1], activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Model Summary:")
model.summary()

# ===============================
# Train
# ===============================
model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# ===============================
# Evaluate
# ===============================
loss, acc = model.evaluate(X_test, y_test)
print("\n🔥 Test Accuracy:", acc)

# ===============================
# Save Model (Modern Keras format)
# ===============================
model.save("isl_landmark_model.keras")

print("✅ Model saved as isl_landmark_model.keras")

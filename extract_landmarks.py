import cv2
import os
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

dataset_path = "dataset"

data = []
labels = []
class_names = sorted(os.listdir(dataset_path))

print("Class order:", class_names)

for label_index, class_name in enumerate(class_names):
    class_folder = os.path.join(dataset_path, class_name)

    for img_name in os.listdir(class_folder):
        img_path = os.path.join(class_folder, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            landmark_list = []

            for lm in hand_landmarks.landmark:
                landmark_list.append(lm.x)
                landmark_list.append(lm.y)
                landmark_list.append(lm.z)

            data.append(landmark_list)
            labels.append(label_index)

data = np.array(data)
labels = np.array(labels)

np.save("X.npy", data)
np.save("y.npy", labels)

print("Extraction complete")
print("Data shape:", data.shape)

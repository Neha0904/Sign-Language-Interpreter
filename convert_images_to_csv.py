import cv2
import os
import csv
import mediapipe as mp

DATASET_DIR = "dataset"
CSV_FILE = "hand_landmarks.csv"

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.7
)

with open(CSV_FILE, "w", newline="") as f:
    writer = csv.writer(f)

    for label in os.listdir(DATASET_DIR):
        label_path = os.path.join(DATASET_DIR, label)

        if not os.path.isdir(label_path):
            continue
        print(f"Processing label: {label}")

        for img_name in os.listdir(label_path):
            img_path = os.path.join(label_path, img_name)

            image = cv2.imread(img_path)
            if image is None:
                continue

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            left_hand = [0] * 63
            right_hand = [0] * 63

            if results.multi_hand_landmarks:
                for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                    features = []
                    for lm in hand_lms.landmark:
                        features.extend([lm.x, lm.y, lm.z])

                    hand_label = results.multi_handedness[idx].classification[0].label
                    if hand_label == "Left":
                        left_hand = features
                    else:
                        right_hand = features

            row = left_hand + right_hand
            row.append(label)
            writer.writerow(row)

hands.close()
print("Two-hand CSV created successfully")

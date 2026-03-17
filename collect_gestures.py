import cv2
import time
import os
import json
import numpy as np
import mediapipe as mp
from collections import deque

# ---------------- CONFIG ----------------
DATA_DIR = "gesture_data"
os.makedirs(DATA_DIR, exist_ok=True)

WINDOW_SIZE = 16
STRIDE = 4
NO_GESTURE_LABEL = 0

LABEL_PATH = "labels.json"
with open(LABEL_PATH, "r") as f:
    LABEL_MAP = json.load(f)

# Reverse map for UI
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}

# Key bindings (keyboard key → label id)
KEY_TO_LABEL = {
    ord('0'): LABEL_MAP.get(ID_TO_LABEL[0]),
    ord('1'): LABEL_MAP.get(ID_TO_LABEL[1]),
    ord('2'): LABEL_MAP.get(ID_TO_LABEL[2]),
    ord('3'): LABEL_MAP.get(ID_TO_LABEL[3]),
    ord('4'): LABEL_MAP.get(ID_TO_LABEL[4]),
    ord('5'): LABEL_MAP.get(ID_TO_LABEL[5]),
}


# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def landmarks_to_array(hand):
    return np.array(
        [[lm.x, lm.y, lm.z] for lm in hand.landmark],
        dtype=np.float32
    ).flatten()

# ---------------- MAIN ----------------
def main():
    cap = cv2.VideoCapture(0)
    buffer = deque(maxlen=WINDOW_SIZE * 4)

    current_label = NO_GESTURE_LABEL
    sample_counter = 0
    prev_time = time.time()

    print("[1 - 5] set gesture label | [q] quit")

    with mp_hands.Hands(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            hand_present = res.multi_hand_landmarks is not None

            # ---- Collect landmarks or zeros ----
            if hand_present:
                lm = landmarks_to_array(res.multi_hand_landmarks[0])
            else:
                lm = np.zeros(63, dtype=np.float32)

            buffer.append(lm)

            # ---- Draw landmarks ----
            if hand_present:
                for hand in res.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame, hand, mp_hands.HAND_CONNECTIONS
                    )

            # ---- Sliding window extraction ----
            if len(buffer) >= WINDOW_SIZE:
                if sample_counter % STRIDE == 0:
                    window = np.array(
                        list(buffer)[-WINDOW_SIZE:],
                        dtype=np.float32
                    )

                    label = current_label
                    filename = f"{label}_{int(time.time())}_{sample_counter}.npz"

                    np.savez(
                        os.path.join(DATA_DIR, filename),
                        X=window,
                        y=label
                    )

                sample_counter += 1

            # ---- UI ----
            label_text = (
                "NO_GESTURE"
                if current_label == NO_GESTURE_LABEL
                else ID_TO_LABEL.get(current_label, "UNKNOWN")
            )

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (30, 30, 30), -1)
            cv2.putText(frame, f"Label: {label_text}",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

            status = "HAND" if hand_present else "NO HAND"
            cv2.putText(frame, status,
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

            # FPS
            curr_time = time.time()
            fps = 1 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {int(fps)}",
                        (300, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)

            cv2.imshow("Sliding Window Gesture Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            # ---- Controls ----
            if key in KEY_TO_LABEL:
                if current_label != KEY_TO_LABEL[key]:
                    current_label = KEY_TO_LABEL[key]
                else:
                    current_label = NO_GESTURE_LABEL
                print("Gesture label set:", ID_TO_LABEL[current_label])

            elif key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

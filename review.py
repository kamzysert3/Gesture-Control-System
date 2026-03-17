import os
import cv2
import numpy as np

DATA_DIR = "gesture_data"

# MediaPipe hand connections (hardcoded so you don't need mediapipe installed)
HAND_CONNECTIONS = [
    (0,1),  (1,2),  (2,3),  (3,4),      # Thumb
    (0,5),  (5,6),  (6,7),  (7,8),      # Index
    (0,9),  (9,10), (10,11),(11,12),    # Middle
    (0,13), (13,14),(14,15),(15,16),    # Ring
    (0,17), (17,18),(18,19),(19,20)     # Pinky
]


def load_npz_files(data_dir):
    files = []
    for root, dirs, filenames in os.walk(data_dir):
        for f in filenames:
            if f.endswith(".npz"):
                files.append(os.path.join(root, f))
    return files


def draw_hand(frame, landmarks):
    """ landmarks is (21, 3) array """
    h, w, _ = frame.shape

    # Draw connections
    for a, b in HAND_CONNECTIONS:
        xa, ya = int(landmarks[a][0] * w), int(landmarks[a][1] * h)
        xb, yb = int(landmarks[b][0] * w), int(landmarks[b][1] * h)
        cv2.line(frame, (xa, ya), (xb, yb), (0,255,0), 2)

    # Draw points
    for (x, y, z) in landmarks:
        cx, cy = int(x * w), int(y * h)
        cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)


def play_sequence(seq, label, filename):
    """
    seq: shape (16, 63)
    label: string
    """
    for frame_array in seq:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        landmarks = frame_array.reshape(21, 3)
        draw_hand(frame, landmarks)

        cv2.putText(frame, f"Label: {label}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.putText(frame, f"File: {os.path.basename(filename)}", (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)
        cv2.putText(frame, "Commands: [d]=delete [m]=relabel [n]=next [q]=quit", (10,450),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        cv2.imshow("Gesture Review", frame)
        key = cv2.waitKey(80) & 0xFF
        if key == ord('n') or key == ord('d') or key == ord('m'):
            return key

    return cv2.waitKey(0) & 0xFF


def main():
    files = load_npz_files(DATA_DIR)
    print(f"Found {len(files)} .npz files")

    for filepath in files:
        with np.load(filepath, allow_pickle=True) as data:
            seq = data["X"]
            label = str(data["y"])

        key = play_sequence(seq, label, filepath)

        # Press 'd' to delete
        if key == ord('d'):
            print("Deleting", filepath)
            os.remove(filepath)
            continue

        # Press 'm' to move/relabel
        if key == ord('m'):
            new_label = input(f"Enter new label for {filepath}: ").strip()

            if new_label:
                new_dir = os.path.join(DATA_DIR, new_label)
                os.makedirs(new_dir, exist_ok=True)

                new_path = os.path.join(new_dir, os.path.basename(filepath))
                print(f"Relabeling and moving to {new_path}")

                # Save updated file with new label
                np.savez(new_path, X=seq, y=new_label)
                os.remove(filepath)

        # Press 'q' to quit
        if key == ord('q'):
                break

        # Press 'n' → skip to next sample
        print("Next...")


    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

import numpy as np
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter

DATA_DIR = "gesture_data"
WINDOW_SIZE = 16
SAVE_DIR = "dataset"
os.makedirs(SAVE_DIR, exist_ok=True)

NO_GESTURE_LABEL = 0

def load_data():
    files = glob.glob(os.path.join(DATA_DIR, "*.npz"))
    np.random.shuffle(files)

    X, y = [], []

    for f in files:
        d = np.load(f, allow_pickle=True)

        seq = d["X"].astype(np.float32)
        label = int(d["y"])

        # Strict validation
        if seq.shape != (WINDOW_SIZE, 63):
            continue

        X.append(seq)
        y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    return X, y

def balance_dataset(X, y, max_no_gesture_ratio=2.0):
    counts = Counter(y)

    gesture_labels = [k for k in counts if k != NO_GESTURE_LABEL]
    max_gesture = max(counts[k] for k in gesture_labels)

    allowed_no_gesture = int(max_gesture * max_no_gesture_ratio)

    keep_indices = []

    no_gesture_seen = 0
    for i, label in enumerate(y):
        if label == NO_GESTURE_LABEL:
            if no_gesture_seen < allowed_no_gesture:
                keep_indices.append(i)
                no_gesture_seen += 1
        else:
            keep_indices.append(i)

    return X[keep_indices], y[keep_indices]

if __name__ == "__main__":
    X, y = load_data()

    print("Before balance:", Counter(y))

    X, y = balance_dataset(X, y)

    print("After balance:", Counter(y))

    # Encode labels (NO_GESTURE becomes a valid class)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y_enc,
        test_size=0.15,
        random_state=42,
        stratify=y_enc
    )

    np.savez(
        os.path.join(SAVE_DIR, "dataset.npz"),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        classes=le.classes_
    )

    print("Saved dataset:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("Classes:", le.classes_)

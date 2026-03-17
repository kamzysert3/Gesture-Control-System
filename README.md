# Gesture Control System

A Python-based system for collecting, training, and running hand gesture recognition from webcam input.

Features:
- Collect gesture landmark data from MediaPipe (or other sensors) and store as `.npz`
- Preprocess and prepare datasets for model training
- Train classification models and export `gesture_model` artifacts
- Real-time inference via webcam to control actions through gestures

## Repository structure

- `collect_gestures.py` : data capture from webcam and label controller input
- `prepare_dataset.py` : merging and conversion of raw captures into dataset arrays
- `train_model.ipynb` : notebook for model development and training experiments
- `gesture_control_system.ipynb` : interactive inference/demo workflow
- `review.py` : evaluation / playback tools
- `labels.json` : gesture label mapping
- `dataset/` : processed `.npz` dataset
- `gesture_data/` : raw per-record `.npz` captures
- `gesture_model/` : trained model files and `classes.json`
- `gesture_model_full/` : full model export (if used)
- `requirements.txt` : Python package dependencies

## Quickstart

1. Clone repository

   ```bash
   git clone <repo-url>
   cd "Gesture Control System"
   ```

2. Create virtual environment and install

   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   # source venv/bin/activate  # macOS/Linux
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Capture gesture data

   ```bash
   python collect_gestures.py
   ```

4. Prepare dataset

   ```bash
   python prepare_dataset.py
   ```

5. Train model

   - Run `train_model.ipynb` in Jupyter, or
   - use your own training script in `train_model.ipynb`

6. Run inference / demo

   ```bash
   python gesture_control_system.py  # if exists as script, or use notebook
   ```

## Using saved model

1. Ensure model weights and `classes.json` are present in `gesture_model/`.
2. Inference likely code path:
   - load model (TensorFlow/Keras / PyTorch) from `gesture_model/`
   - load `labels.json` / `classes.json`
   - run live webcam loop to predict gestures

## Notes

- Use consistent lighting and compact background when collecting new gestures.
- The app may require focus on a target window depending on action simulation semantics.
- This project is intended for experimentation and learning; adapt pipeline to your choice of model and data.

## LICENSE

MIT


# Handwriting Recognition System

A small EMNIST ByClass handwriting recognizer using HOG features and
K-Nearest Neighbors (KNN). You can draw characters on a canvas (mouse, touch
screen or stylus) or upload an image. Works on Windows, Linux and macOS.

## Project structure

```
.
├── app.py                  # Streamlit application
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── requirements.txt
├── data/                   # CSV dataset files go here
│   ├── emnist-byclass-train.csv
│   └── emnist-byclass-test.csv
├── models/                 # Trained model is saved here
│   └── knn_hog_all_csvs.joblib
└── src/
    ├── image_processing.py
    └── recognition.py
```

## Pipeline

1. Input image (canvas drawing or uploaded file)
2. Grayscale conversion and Gaussian blur
3. Otsu thresholding
4. Connected-component / contour-based character segmentation
5. Character normalization to 28x28
6. HOG feature extraction
7. KNN classification
8. Display recognized text and detected character boxes

## Dataset

Use the already-downloaded Kaggle EMNIST CSV files and place them in the
`data/` folder. This project does not download the dataset or use the `emnist`
package. ByClass contains 62 classes: digits 0-9, uppercase A-Z, and lowercase
a-z. The CSV loader reads in chunks and keeps a reservoir sample per class, so
training does not load the full 1.35 GB file into memory. Images are transposed
from the EMNIST CSV layout when loaded.

## Setup

All commands are run from the project root folder.

### Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, skip it and call the venv's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Debian/Ubuntu you may first need `sudo apt install python3-venv`.

### requirements.txt

Make sure it includes the canvas component:

```
streamlit
streamlit-drawable-canvas-fix
opencv-python-headless
numpy
pillow
scikit-learn
scikit-image
joblib
pandas
```

If you hit an `image_to_url` error with the original `streamlit-drawable-canvas`
package, use the `-fix` fork listed above (the import name is the same).

## Train the model

Paths are relative to the project root, and forward slashes work on every
operating system.

```bash
python train.py --csv data/emnist-byclass-train.csv --samples-per-class 250
```

The training command evaluates a held-out split and saves the model into the
`models/` folder. `app.py` loads `models/knn_hog_all_csvs.joblib`, so make sure
that file exists after training (rename the output, or change `MODEL_PATH` in
`app.py`, if your training script saves under a different name). Use `--csv`
to point to the CSV if it is stored somewhere else.

## Evaluate on the test CSV

This evaluates the first 10,000 rows by default; change `--max-rows` to
evaluate a different number of rows.

```bash
python evaluate.py --csv data/emnist-byclass-test.csv --max-rows 10000
```

## Run the application

```bash
streamlit run app.py
```

Then open http://localhost:8501. Choose **Draw on canvas** or **Upload image**.

## Tips for good results

* Draw with a thick pen (about 8 to 12 px) in the canvas.
* For uploads, use a white sheet and a dark pen.
* Write separated block letters and digits, not joined cursive writing.
* Leave a clear gap between letters, and a larger gap between words.
* Keep the camera directly above the paper and avoid shadows, blur and strong rotation.
* Use one or two short lines.
* Test with visually distinct letters first.

## Troubleshooting

* **"The trained model was not found"**: run the training command and check
  that `models/knn_hog_all_csvs.joblib` exists.
* **`ModuleNotFoundError: src`**: run all commands from the project root.
* **`image_to_url` error on the canvas**: install `streamlit-drawable-canvas-fix`
  instead of `streamlit-drawable-canvas`.
* **Linux: `libGL.so.1` error from OpenCV**: install `opencv-python-headless`
  instead of `opencv-python`.

## Known limitations

Contour segmentation treats connected components as characters. If two letters
touch, or if a letter has disconnected parts (for example, the dot of `i` or
`j`), the segmentation may split or merge them. Spaces are estimated from
horizontal gaps. The KNN model may confuse visually similar classes, especially
uppercase/lowercase pairs such as C/c, O/o, P/p, S/s, V/v, W/w, X/x, and Z/z.

This is an educational prototype, not production OCR.
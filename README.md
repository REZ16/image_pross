# Handwriting Recognition System

A small EMNIST ByClass handwriting recognizer using HOG features and
K-Nearest Neighbors (KNN).

## Pipeline

1. Input image
2. Grayscale conversion and Gaussian blur
3. Otsu thresholding
4. Connected-component / contour-based character segmentation
5. Character normalization to 28x28
6. HOG feature extraction
7. KNN classification
8. Display recognized text and detected character boxes

## Dataset

Use the already-downloaded Kaggle CSV files; this project does not download the
dataset or use the `emnist` package. ByClass contains 62 classes: digits 0-9,
uppercase A-Z, and lowercase a-z. The CSV loader reads in chunks and keeps a
reservoir sample per class, so training does not load the full 1.35 GB file into
memory. Images are transposed from the EMNIST CSV layout when loaded.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Train the model

```powershell
python train.py --csv "C:\Users\mh22a\Downloads\handwriting_recognition_project\handwriting_recognition_project\handwriting_recognition_project\emnist-byclass-train.csv" --samples-per-class 250
```

The training command evaluates a held-out split and saves
`models/knn_hog_pipeline.joblib`. Override `--csv` with the location of your
local training CSV if it differs.

## Evaluate on the test CSV

This evaluates the first 10,000 rows by default; change `--max-rows` to evaluate
a different number of rows.

```powershell
python evaluate.py --csv "C:\Users\mh22a\Downloads\handwriting_recognition_project\handwriting_recognition_project\handwriting_recognition_project\emnist-byclass-test.csv" --max-rows 10000
```

## Run the application

```powershell
streamlit run app.py
```

## Important demo advice

- Use a white sheet and dark pen.
- Write separated block letters and digits, not joined cursive writing.
- Keep the camera directly above the paper.
- Use one or two short lines.
- Avoid shadows, blur, and strong rotation.
- Test with letters that are visually distinct first.

## Known limitations

Contour segmentation treats connected components as characters. If two letters
touch, or if a letter has disconnected parts (for example, the dot of `i` or `j`),
the segmentation may split or merge them. Spaces are estimated from horizontal gaps.
The KNN model may confuse visually similar classes, especially uppercase/lowercase
pairs such as C/c, O/o, P/p, S/s, V/v, W/w, X/x, and Z/z.

This is an educational prototype, not production OCR.

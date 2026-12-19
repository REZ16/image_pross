# Handwriting Recognition System

A one-day academic prototype for recognizing handwritten English digits and letters
using traditional image processing, HOG features, and K-Nearest Neighbors (KNN).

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

This project uses **EMNIST ByClass** through the `emnist` Python package.
ByClass contains 62 classes: digits 0-9, uppercase A-Z, and lowercase a-z.

The training script selects a balanced subset from the training set to keep
training time and KNN memory usage manageable.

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
python train.py
```

Default: 250 examples per class, K=3. For a faster first test:

```powershell
python train.py --samples-per-class 100
```

The first run downloads EMNIST. Internet access is required for this step.
The trained model is saved to `models/knn_hog.joblib`.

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

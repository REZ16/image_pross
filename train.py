import argparse
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer

from src.recognition import extract_hog_features

DEFAULT_DATA_DIR = Path(
    r"C:\Users\mh22a\Downloads\handwriting_recognition_project"
    r"\handwriting_recognition_project\handwriting_recognition_project"
)


def balanced_subset(images, labels, samples_per_class, seed=42):
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        count = min(samples_per_class, len(indices))
        chosen.extend(rng.choice(indices, size=count, replace=False))
    chosen = np.asarray(chosen)
    rng.shuffle(chosen)
    return images[chosen], labels[chosen]


def load_emnist_csv(csv_path: Path, transpose_images: bool = True):
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    # Headerless CSV: col 0 is label, cols 1..784 are 28x28 pixels.
    data = np.loadtxt(csv_path, delimiter=",", dtype=np.uint8)
    labels = data[:, 0].astype(np.int32)
    images = data[:, 1:].reshape(-1, 28, 28)

    if transpose_images:
        # Kaggle EMNIST CSVs match the standard EMNIST transpose convention.
        images = np.transpose(images, (0, 2, 1))
    return images, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATA_DIR / "emnist-byclass-train.csv",
    )
    parser.add_argument("--samples-per-class", type=int, default=250)
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--no-transpose", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/knn_hog_pipeline.joblib"),
    )
    args = parser.parse_args()

    print(f"Loading {args.csv}...")
    images, labels = load_emnist_csv(args.csv, transpose_images=not args.no_transpose)

    images, labels = balanced_subset(images, labels, args.samples_per_class)
    print(f"Selected {len(images)} balanced training images.")

    img_train, img_val, y_train, y_val = train_test_split(
        images, labels, test_size=0.15, random_state=42, stratify=labels
    )

    pipe = Pipeline([
        ("hog", FunctionTransformer(extract_hog_features, validate=False)),
        ("norm", Normalizer(norm="l2")),
        ("knn", KNeighborsClassifier(
            n_neighbors=args.neighbors,
            weights="distance",
            algorithm="brute",
            n_jobs=-1,
        )),
    ])

    print("Fitting Pipeline (HOG + L2 normalization + KNN)...")
    pipe.fit(img_train, y_train)

    predictions = pipe.predict(img_val)
    accuracy = accuracy_score(y_val, predictions)
    print(f"Validation accuracy: {accuracy:.4f}")
    print(classification_report(y_val, predictions, zero_division=0))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipe,
            "accuracy": accuracy,
            "samples_per_class": args.samples_per_class,
            "neighbors": args.neighbors,
        },
        args.out,
        compress=3,
    )
    print(f"Saved pipeline to {args.out}")


if __name__ == "__main__":
    main()
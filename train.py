import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer

from src.recognition import extract_hog_features

DEFAULT_DATA_DIR = Path(
    "data"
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


def load_single_csv(csv_path: Path, transpose_images: bool = True):
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    # Fast path for large EMNIST CSVs; falls back to np.loadtxt if pandas isn't installed.
    try:
        data = pd.read_csv(csv_path, header=None, dtype=np.uint8).to_numpy()
    except ImportError:
        data = np.loadtxt(csv_path, delimiter=",", dtype=np.uint8)

    labels = data[:, 0].astype(np.int32)
    images = data[:, 1:].reshape(-1, 28, 28)

    if transpose_images:
        images = np.transpose(images, (0, 2, 1))
    return images, labels


def load_all_train_csvs(data_dir: Path, pattern: str = "*-train.csv", transpose_images: bool = True):
    csv_files = sorted(data_dir.glob(pattern))
    if not csv_files:
        raise FileNotFoundError(f"No CSVs matching '{pattern}' in {data_dir}")

    all_images, all_labels = [], []
    for csv_path in csv_files:
        print(f"Loading {csv_path.name}...")
        imgs, lbls = load_single_csv(csv_path, transpose_images=transpose_images)
        print(f"  -> {len(imgs)} rows, classes {lbls.min()}..{lbls.max()}")
        all_images.append(imgs)
        all_labels.append(lbls)

    return np.concatenate(all_images, axis=0), np.concatenate(all_labels, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder containing EMNIST CSV files.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional single CSV. If omitted, loads all *-train.csv files in --data-dir.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*-train.csv",
        help="Glob pattern when --csv is not set (e.g. 'emnist-byclass-train.csv' or '*-train.csv').",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=0,
        help="Max samples per class; use 0 or -1 for all available rows.",
    )
    parser.add_argument(
        "--max-total",
        type=int,
        default=0,
        help="Optional cap on total rows after loading (0 = no cap).",
    )
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--no-transpose", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/knn_hog_pipeline.joblib"),
    )
    args = parser.parse_args()

    transpose = not args.no_transpose
    if args.csv is not None:
        print(f"Loading {args.csv}...")
        images, labels = load_single_csv(args.csv, transpose_images=transpose)
    else:
        images, labels = load_all_train_csvs(
            args.data_dir, pattern=args.pattern, transpose_images=transpose
        )

    if args.samples_per_class > 0:
        images, labels = balanced_subset(images, labels, args.samples_per_class)
        print(f"Selected {len(images)} balanced training images.")
    else:
        print(f"Using ALL {len(images)} loaded images (unbalanced).")

    if args.max_total > 0 and len(images) > args.max_total:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(images), size=args.max_total, replace=False)
        images, labels = images[idx], labels[idx]
        print(f"Capped to {len(images)} total images.")

    # Stratify only works if every class has at least 2 samples.
    _, counts = np.unique(labels, return_counts=True)
    stratify_labels = labels if counts.min() >= 2 else None

    img_train, img_val, y_train, y_val = train_test_split(
        images, labels, test_size=0.15, random_state=42, stratify=stratify_labels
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
            "source": str(args.csv or args.pattern),
        },
        args.out,
        compress=3,
    )
    print(f"Saved pipeline to {args.out}")


if __name__ == "__main__":
    main()
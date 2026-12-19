import argparse
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score

from src.dataset import load_emnist_csv
from src.recognition import decode_label


DEFAULT_DATA_DIR = Path(
    r"C:\Users\mh22a\Downloads\handwriting_recognition_project"
    r"\handwriting_recognition_project\handwriting_recognition_project"
)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the saved pipeline on local EMNIST ByClass test data."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATA_DIR / "emnist-byclass-test.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/knn_hog_pipeline.joblib"),
    )
    parser.add_argument("--max-rows", type=int, default=10000)
    parser.add_argument("--show-samples", type=int, default=10)
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    saved = joblib.load(args.model)
    if "pipeline" not in saved:
        raise KeyError(f"Expected 'pipeline' in model bundle; found {list(saved.keys())}")
    if args.max_rows < 1:
        parser.error("--max-rows must be greater than zero")
    if args.show_samples < 0:
        parser.error("--show-samples cannot be negative")

    images, labels = load_emnist_csv(args.csv, max_rows=args.max_rows)
    predictions = saved["pipeline"].predict(images)
    print(f"Evaluated {len(labels)} rows; accuracy: {accuracy_score(labels, predictions):.4f}")
    for actual, predicted in zip(labels[: args.show_samples], predictions[: args.show_samples]):
        print(f"actual={decode_label(actual)!r} predicted={decode_label(predicted)!r}")


if __name__ == "__main__":
    main()

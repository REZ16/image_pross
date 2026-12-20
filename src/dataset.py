from itertools import islice
from pathlib import Path

import numpy as np


def load_emnist_csv(
    csv_path: Path,
    *,
    max_rows: int | None = None,
    samples_per_class: int | None = None,
    seed: int = 42,
    chunk_size: int = 4096,
    transpose_images: bool = True,
):
    """Load EMNIST CSV images in chunks, optionally keeping a balanced sample."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be greater than zero")
    if samples_per_class is not None and samples_per_class < 1:
        raise ValueError("samples_per_class must be greater than zero")
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")

    rng = np.random.default_rng(seed)
    selected_images = [[] for _ in range(62)] if samples_per_class else None
    selected_labels = [[] for _ in range(62)] if samples_per_class else None
    seen_per_class = np.zeros(62, dtype=np.int64)
    image_chunks = []
    label_chunks = []
    rows_read = 0

    with csv_path.open("r", newline="") as stream:
        while max_rows is None or rows_read < max_rows:
            lines = list(islice(stream, min(chunk_size, (max_rows or chunk_size) - rows_read)))
            if not lines:
                break

            chunk = np.loadtxt(lines, delimiter=",", dtype=np.uint8, ndmin=2)
            if chunk.shape[1] != 785:
                raise ValueError(
                    f"Expected 785 columns in {csv_path}, found {chunk.shape[1]}"
                )
            labels = chunk[:, 0].astype(np.int32)
            if np.any(labels >= 62):
                raise ValueError(f"Found an EMNIST ByClass label outside 0-61 in {csv_path}")
            images = chunk[:, 1:].reshape(-1, 28, 28)
            if transpose_images:
                images = images.transpose(0, 2, 1)

            if samples_per_class is None:
                image_chunks.append(images.copy())
                label_chunks.append(labels)
            else:
                for image, label_value in zip(images, labels):
                    label = int(label_value)
                    seen_per_class[label] += 1
                    class_images = selected_images[label]
                    class_labels = selected_labels[label]
                    if len(class_images) < samples_per_class:
                        class_images.append(image.copy())
                        class_labels.append(label)
                    else:
                        index = int(rng.integers(seen_per_class[label]))
                        if index < samples_per_class:
                            class_images[index] = image.copy()

            rows_read += len(chunk)

    if samples_per_class is None:
        if not image_chunks:
            raise ValueError(f"No data rows found in {csv_path}")
        return np.concatenate(image_chunks), np.concatenate(label_chunks)

    images_out = []
    labels_out = []
    for label, class_images in enumerate(selected_images):
        if class_images:
            images_out.extend(class_images)
            labels_out.extend(selected_labels[label])
    if not images_out:
        raise ValueError(f"No data rows found in {csv_path}")

    images_out = np.stack(images_out).astype(np.uint8, copy=False)
    labels_out = np.asarray(labels_out, dtype=np.int32)
    order = rng.permutation(len(labels_out))
    return images_out[order], labels_out[order]

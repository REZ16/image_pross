import numpy as np
from skimage.feature import hog

def extract_hog_features(images):
    """Extract a HOG descriptor from each 28x28 grayscale/binary image."""
    images = np.asarray(images)
    if images.ndim == 2:
        images = images[np.newaxis, ...]
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("HOG input must have shape (n, 28, 28)")

    features = []
    for image in images:
        image = np.asarray(image, dtype=np.uint8)
        descriptor = hog(
            image,
            orientations=9,
            pixels_per_cell=(7, 7),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )
        features.append(descriptor)
    return np.asarray(features, dtype=np.float32)


def decode_label(label):
    """Convert EMNIST ByClass indices (0-61) to 0-9, A-Z, and a-z."""
    label = int(label)
    if 0 <= label <= 9:
        return chr(label + 48)
    if 10 <= label <= 35:
        return chr(label + 55)
    if 36 <= label <= 61:
        return chr(label + 61)
    return "?"

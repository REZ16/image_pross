import cv2
import numpy as np

def preprocess_image(image):
    """Convert a BGR/RGB image to grayscale and an ink-white binary image."""
    if image is None:
        raise ValueError("Could not read the uploaded image.")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return gray, binary


def group_boxes_into_lines(boxes):
    """Group character boxes into text lines, then sort each line left-to-right."""
    if not boxes:
        return []

    boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
    median_h = float(np.median([b[3] for b in boxes]))
    line_tolerance = max(10, 0.6 * median_h)

    lines = []
    for box in boxes:
        x, y, w, h = box
        cy = y + h / 2
        best_line = None
        best_distance = None

        for line in lines:
            line_cy = np.mean([item[1] + item[3] / 2 for item in line])
            distance = abs(cy - line_cy)
            if distance <= line_tolerance and (
                best_distance is None or distance < best_distance
            ):
                best_line = line
                best_distance = distance

        if best_line is None:
            lines.append([box])
        else:
            best_line.append(box)

    lines.sort(key=lambda line: np.mean([b[1] + b[3] / 2 for b in line]))
    for line in lines:
        line.sort(key=lambda b: b[0])
    return lines


def segment_characters(binary, min_area=12):
    """Find connected components and return ordered character crops and boxes."""
    contours, _ = cv2.findContours(
        binary.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h >= min_area and h >= 3 and w >= 2:
            boxes.append((x, y, w, h))

    lines = group_boxes_into_lines(boxes)
    result = []

    for line_index, line in enumerate(lines):
        for box in line:
            x, y, w, h = box
            crop = binary[y:y+h, x:x+w]
            result.append({"crop": crop, "box": box, "line": line_index})

    return result, lines


def normalize_character(char_image):
    """Keep aspect ratio, fit the character in a 20x20 area, and center it."""
    if char_image is None:
        return np.zeros((28, 28), dtype=np.uint8)

    char_image = np.asarray(char_image)
    if char_image.size == 0 or char_image.ndim not in (2, 3):
        return np.zeros((28, 28), dtype=np.uint8)
    if char_image.ndim == 3:
        if char_image.shape[2] == 3:
            char_image = cv2.cvtColor(char_image, cv2.COLOR_BGR2GRAY)
        elif char_image.shape[2] == 4:
            char_image = cv2.cvtColor(char_image, cv2.COLOR_BGRA2GRAY)
        else:
            return np.zeros((28, 28), dtype=np.uint8)
    char_image = np.asarray(char_image, dtype=np.uint8)

    h, w = char_image.shape[:2]
    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(char_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas


def draw_detections(image, segmented, predictions):
    """Draw a rectangle and predicted character around every detected component."""
    if len(segmented) != len(predictions):
        raise ValueError("Each segmented character must have exactly one prediction")

    output = image.copy()
    for item, character in zip(segmented, predictions):
        x, y, w, h = item["box"]
        cv2.rectangle(output, (x, y), (x+w, y+h), (30, 180, 70), 2)
        cv2.putText(
            output, character, (x, max(18, y-5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 80, 220), 2,
            cv2.LINE_AA
        )
    return output

import os

import cv2
import numpy as np
from tensorflow.keras.models import load_model

SEG_MODEL_PATH = "tumor_segmentation_model.keras"
SEG_INPUT_SIZE = (256, 256)


def load_segmentation_model(model_path=SEG_MODEL_PATH):
    if not os.path.exists(model_path):
        return None
    return load_model(model_path)


def _brain_mask(image_rgb):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    brain = _largest_component(mask > 0)
    return brain


def _inner_brain_mask(image_rgb, core_fraction=0.10, erosion_iters=1):
    """
    Build a strict intracranial mask:
    - removes outer skull/rim band using distance-to-edge
    - keeps only central tissue where tumors are expected
    """
    brain = _brain_mask(image_rgb).astype(np.uint8)
    if not np.any(brain):
        return brain > 0

    # Distance from brain boundary (inside region only).
    dist = cv2.distanceTransform(brain, cv2.DIST_L2, 5)
    max_dist = float(np.max(dist))
    if max_dist <= 0:
        return brain > 0

    # Exclude a boundary band of ~core_fraction of brain radius to suppress skull highlights.
    core_fraction = float(np.clip(core_fraction, 0.02, 0.35))
    core = dist > (core_fraction * max_dist)

    # Mild erosion to further cut residual ring activations.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    erosion_iters = int(max(0, min(3, erosion_iters)))
    if erosion_iters > 0:
        core = cv2.erode(core.astype(np.uint8), kernel, iterations=erosion_iters) > 0
    return core


def _largest_component(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return labels == largest


def _heuristic_segmentation(image_rgb, core_fraction=0.10, erosion_iters=1):
    # Fallback "classical segmentation" when no learned segmentation model is present.
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
    thr_val = max(170, int(np.percentile(blur, 94)))
    lesion = blur >= thr_val
    lesion = np.logical_and(lesion, _inner_brain_mask(image_rgb, core_fraction=core_fraction, erosion_iters=erosion_iters))

    kernel = np.ones((3, 3), np.uint8)
    lesion_u8 = cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=1)
    lesion_u8 = cv2.morphologyEx(lesion_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    components = lesion_u8 > 0
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        components.astype(np.uint8), connectivity=8
    )
    h, w = components.shape
    inner = _inner_brain_mask(image_rgb, core_fraction=core_fraction, erosion_iters=erosion_iters)
    brain = _brain_mask(image_rgb)
    brain_u8 = brain.astype(np.uint8)
    dist_to_edge = cv2.distanceTransform(brain_u8, cv2.DIST_L2, 5)
    max_edge_dist = float(np.max(dist_to_edge)) if np.any(brain_u8) else 1.0
    rim_band = np.logical_and(brain, np.logical_not(inner))
    best_label = 0
    best_score = -1.0
    best_area = -1
    for label in range(1, num_labels):
        x, y, cw, ch, area = stats[label]
        cx, cy = centroids[label]
        region = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = float(cv2.arcLength(contours[0], True)) if contours else 0.0
        circularity = (4.0 * np.pi * float(area) / (perimeter * perimeter)) if perimeter > 0 else 0.0
        circularity = float(np.clip(circularity, 0.0, 1.0))
        aspect_ratio = float(max(cw, ch) / max(min(cw, ch), 1))
        elongation_penalty = 1.0 / aspect_ratio
        edge_depth = float(dist_to_edge[int(np.clip(round(cy), 0, h - 1)), int(np.clip(round(cx), 0, w - 1))])
        edge_depth_norm = edge_depth / max(max_edge_dist, 1e-6)
        # Penalize peripheral blobs that are likely skull/rim artifacts.
        score = float(area) * (circularity ** 1.2) * elongation_penalty * (0.35 + 0.65 * edge_depth_norm)
        if score > best_score:
            best_score = score
            best_area = int(area)
            best_label = label
    if best_label <= 0:
        return np.zeros_like(components, dtype=bool)
    selected = labels == best_label
    return selected


def predict_tumor_mask(image_pil, seg_model=None, threshold=0.5):
    image_rgb = np.array(image_pil.convert("RGB"))
    h, w = image_rgb.shape[:2]

    if seg_model is not None:
        resized = cv2.resize(image_rgb, (SEG_INPUT_SIZE[1], SEG_INPUT_SIZE[0]))
        x = resized.astype(np.float32) / 255.0
        x = np.expand_dims(x, axis=0)
        pred = seg_model.predict(x, verbose=0)[0]

        if pred.ndim == 3:
            pred = pred[..., 0]
        pred = cv2.resize(pred, (w, h))
        mask = pred > threshold
        mask = np.logical_and(mask, _inner_brain_mask(image_rgb))
        mask = _largest_component(mask)
    else:
        mask = _heuristic_segmentation(image_rgb)

    return image_rgb, mask


def build_segmentation_overlay(
    image_rgb,
    mask,
    alpha=0.45,
    show_contour=True,
    contour_thickness=2,
    color_rgb=(255, 80, 70),
):
    overlay = image_rgb.copy().astype(np.float32)
    heat_color = np.zeros_like(overlay, dtype=np.float32)
    heat_color[..., 0] = float(color_rgb[0])
    heat_color[..., 1] = float(color_rgb[1])
    heat_color[..., 2] = float(color_rgb[2])

    overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * heat_color[mask]
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    if show_contour:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            thickness = int(max(1, min(6, contour_thickness)))
            cv2.drawContours(overlay, contours, -1, (255, 235, 120), thickness)

    area_percent = float(np.mean(mask) * 100.0)
    return overlay, area_percent

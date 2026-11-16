"""Color and image processing functions."""

import cv2
import numpy as np


# Function to isolate a region of interest (ROI) in the frame
def isolate_roi(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Return the region of interest (ROI) defined by the box."""
    x0, y0, x1, y1 = box
    return frame[y0:y1, x0:x1]


def center_box(frame: np.ndarray, frac: float = 0.2) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of a centered square whose side is `frac` of the frame's shorter side."""
    h, w = frame.shape[:2]
    half = max(1, int(min(h, w) * frac / 2))
    cy, cx = h // 2, w // 2
    return cx - half, cy - half, cx + half, cy + half


# Attempt to find dominant color in the frame using k-means clustering
def dominant_colors(frame: np.ndarray, k: int = 3) -> np.ndarray:
    """Return up to `k` cluster colors (float BGR, 0-255), most common first."""
    # Reshape the frame to a 2D array of pixels
    pixels = frame.reshape(-1, 3).astype(np.float32)

    if len(pixels) == 1:
        # cv2.kmeans reads a single 1x3 row as three 1-D samples, so answer this case directly.
        return pixels.astype(np.float64)
    k = min(k, len(pixels))

    # Convert BGR to Lab for perceptual color distance; k-means uses Euclidean distance.
    # Float input must be scaled to 0-1 for cv2's Lab conversion (L then spans 0-100).
    pixels = cv2.cvtColor(
        (pixels / 255.0).reshape(-1, 1, 3), cv2.COLOR_BGR2Lab
    ).reshape(-1, 3)

    # Use k-means clustering to find the dominant color; fixed seed keeps results stable.
    # cv2.kmeans has no warm-up cost and leaves no worker threads spinning between frames.
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)

    # Attempt to remove duplicate colors and/or group very similar colors together:
    # visit clusters largest first; each joins the first kept color within `tolerance` (Lab
    # distance, i.e. Delta E 1976) as a pixel-count-weighted mean, otherwise it is kept as new.
    tolerance = 20.0  # FIXME: Deal with this magic number!!
    merged: list[np.ndarray] = []
    merged_counts: list[int] = []
    for i in np.argsort(counts)[::-1]:
        for j, color in enumerate(merged):
            if np.linalg.norm(centers[i] - color) <= tolerance:
                total = merged_counts[j] + counts[i]
                merged[j] = (color * merged_counts[j] + centers[i] * counts[i]) / total
                merged_counts[j] = total
                break
        else:
            merged.append(centers[i])
            merged_counts.append(counts[i])

    # Sort merged colors by how many pixels they hold, largest first, and convert back to BGR
    order = np.argsort(merged_counts, kind="stable")[::-1]
    lab = np.array(merged, dtype=np.float32)[order].reshape(-1, 1, 3)
    bgr = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR).reshape(-1, 3)
    return np.clip(bgr * 255.0, 0, 255).astype(np.float64)


##################################
### Samoiloff Effect Functions ###
##################################


# Given a color, attempt to find a color that conceals it
def conceal_color(color: np.ndarray) -> np.ndarray:
    """Return a color that conceals the input color (float BGR, 0-255)."""
    # Convert BGR to Lab in float so L is 0-100 (8-bit Lab scales L to 0-255 and overflows)
    pixel = (np.asarray(color, dtype=np.float32) / 255.0).reshape(1, 1, 3)
    lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2Lab)

    # Invert the L channel to get a concealing color
    lab[..., 0] = 100.0 - lab[..., 0]

    # Convert back to BGR; out-of-gamut results are clipped to 0-255
    concealed_bgr = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR).reshape(3)
    return np.clip(concealed_bgr * 255.0, 0, 255).astype(np.float32)


# Given a frame and concealed color, simulate lighting the object with an LED of that color.
# Light reflecting off a surface is multiplicative (reflectance * illuminant), not an additive
# overlay, so treat the frame as the object's reflectance under white light and relight it.
def conceal_frame(
    frame: np.ndarray, concealed_color: np.ndarray, alpha: float = 0.9
) -> np.ndarray:
    """Relight the frame with a mix of white light (1 - alpha) and the concealed color (alpha)."""
    # Per-channel illuminant gain: ambient white mixed with the LED color, each 0-1
    led = np.asarray(concealed_color, dtype=np.float32) / 255.0
    illuminant = (1.0 - alpha) + alpha * led

    # Reflected light = reflectance * illuminant, broadcast over every pixel
    relit = frame.astype(np.float32) * illuminant

    return np.clip(np.rint(relit), 0, 255).astype(np.uint8)

"""Color and image processing functions."""

import cv2
import numpy as np


def to_lab(bgr: np.ndarray) -> np.ndarray:
    """BGR colors (0-255, any shape ending in 3) to (N, 3) float32 Lab with L in 0-100, where
    Euclidean distance is Delta E 1976."""
    # Float input must be scaled to 0-1 for cv2's Lab conversion (L then spans 0-100).
    pixels = np.asarray(bgr, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    if len(pixels) == 0:  # cv2.cvtColor rejects empty input
        return np.empty((0, 3), np.float32)
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2Lab).reshape(-1, 3)


def from_lab(lab: np.ndarray) -> np.ndarray:
    """CIE Lab colors (L 0-100, any shape ending in 3) to (N, 3) float BGR 0-255, clipped to the
    sRGB gamut. The inverse of `to_lab`."""
    pixels = np.asarray(lab, dtype=np.float32).reshape(-1, 1, 3)
    if len(pixels) == 0:
        return np.empty((0, 3), np.float32)
    bgr = cv2.cvtColor(pixels, cv2.COLOR_Lab2BGR).reshape(-1, 3)
    return np.clip(bgr * 255.0, 0, 255)


def nearest_color(pixels: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Index into `colors` of the perceptually closest color (Lab distance) for each pixel.

    `pixels` is (N, 3) and `colors` (k, 3), both BGR 0-255; returns (N,) indices.
    """
    p = to_lab(pixels)
    c = to_lab(colors)
    distances = ((p[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


# Attempt to find dominant color in the frame using k-means clustering
def dominant_colors(
    frame: np.ndarray, k: int = 3, tolerance: float = 20.0
) -> np.ndarray:
    """Return up to `k` cluster colors (float BGR, 0-255), most common first."""
    # Reshape the frame to a 2D array of pixels
    pixels = frame.reshape(-1, 3).astype(np.float32)

    if len(pixels) == 1:
        # cv2.kmeans reads a single 1x3 row as three 1-D samples, so answer this case directly.
        return pixels.astype(np.float64)
    k = min(k, len(pixels))

    # Convert BGR to Lab for perceptual color distance; k-means uses Euclidean distance.
    pixels = to_lab(pixels)

    # Use k-means clustering to find the dominant color; fixed seed keeps results stable.
    # cv2.kmeans has no warm-up cost and leaves no worker threads spinning between frames.
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)

    # Attempt to remove duplicate colors and/or group very similar colors together:
    # visit clusters largest first; each joins the first kept color within `tolerance` (Lab
    # distance, i.e. Delta E 1976) as a pixel-count-weighted mean, otherwise it is kept as new.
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

    # For the conceal color, pick the highest of R, G, B, set the other two to 0
    # and then scale the highest to 255
    # This seems to work best for any concealable color
    b, g, r = color

    conceal = np.zeros(3, dtype=np.float64)
    if r >= g and r >= b:
        conceal[2] = 255.0
    elif g >= r and g >= b:
        conceal[1] = 255.0
    else:
        conceal[0] = 255.0

    return conceal


# Calculate contrast ratio between color and its background
def contrast_ratio(color: np.ndarray, background: np.ndarray) -> float:
    """Return the contrast ratio between `color` and `background` (float BGR, 0-255)."""

    # Convert BGR to linear RGB (0-1) for luminance calculation
    def linearize(c: np.ndarray) -> np.ndarray:
        c = c / 255.0
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    color_lin = linearize(np.asarray(color, dtype=np.float32))
    background_lin = linearize(np.asarray(background, dtype=np.float32))

    # Calculate relative luminance
    def luminance(c: np.ndarray) -> float:
        return 0.2126 * c[2] + 0.7152 * c[1] + 0.0722 * c[0]

    lum_color = luminance(color_lin)
    lum_background = luminance(background_lin)

    # Calculate contrast ratio
    L1 = max(lum_color, lum_background)
    L2 = min(lum_color, lum_background)
    return (L1 + 0.05) / (L2 + 0.05)

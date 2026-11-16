"""Functions for orchestrating the product/application pipeline."""

from collections.abc import Callable, Iterable

import cv2
import numpy as np

from iis_final.color import dominant_colors

# Frames to drop after changing the LEDs: the camera pipeline buffers a few frames that were
# exposed before the change.
LED_SETTLE_FRAMES = 5


def find_drawing_area(frame: np.ndarray) -> np.ndarray:
    """Return the corners of the illuminated drawing area as float32 [TL, TR, BR, BL].

    The drawing area is the lit (skewed) quadrilateral on a dark background, so Otsu's threshold
    separates it without a hand-tuned level. Its corners are the extremes of the largest bright
    contour: TL has the smallest x+y, BR the largest; TR has the smallest y-x, BL the largest.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("no illuminated drawing area found in the frame")

    points = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    s = points.sum(axis=1)
    d = points[:, 1] - points[:, 0]
    return np.array(
        [
            points[s.argmin()],
            points[d.argmin()],
            points[s.argmax()],
            points[d.argmax()],
        ],
        dtype=np.float32,
    )


def make_frame_processor(
    camera: Iterable[np.ndarray], leds
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a function that warps a frame's drawing area into an upright square.

    The drawing area is located once: the LEDs light it white, one frame is captured, and the
    perspective transform from its four corners to a square is computed. The returned function
    only applies that transform, so it is cheap to call on every frame.
    """
    leds.set_color(
        (255, 255, 255)
    )  # light the drawing area so it stands out from the background
    try:
        frames = iter(camera)
        for _ in range(LED_SETTLE_FRAMES):
            next(frames)
        corners = find_drawing_area(next(frames))
    finally:
        leds.off()

    # Square side: the longest edge of the quadrilateral, so no part is downsampled.
    side = int(
        round(max(np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)))
    )
    square = np.array(
        [[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], dtype=np.float32
    )
    transform_matrix = cv2.getPerspectiveTransform(corners, square)

    def process_frame(frame: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(frame, transform_matrix, (side, side))

    return process_frame


# TODO: Should this be moved to color.py? And should the current functions in color.py be removed
# or added to a new class/pipeline?
class ColorSampler:
    """Calibrated color sampler that isolates drawn colors from the background and LED illumination.

    Calibrate with the drawing area blank, then sample with the LEDs white (the same lighting as
    calibration, under the locked exposure): drawn pixels are the ones that differ from the blank
    reference.
    """

    # Per-channel difference (0-255) from the blank reference that counts as drawn.
    DIFF_THRESHOLD = 30
    # k-means runs every frame; a random subset of the drawn pixels keeps it fast on the Pi.
    MAX_SAMPLE_PIXELS = 2000

    def __init__(self, leds):
        self.leds = leds
        self.leds_on_frame = None
        self._rng = np.random.default_rng(0)

    def calibrate(
        self,
        camera: Iterable[np.ndarray],
        process: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        """Capture the blank drawing area under white LEDs as the reference.

        `process` is the frame processor: the reference must have the same shape as the
        processed frames passed to `isolate_colors`.
        """
        self.leds.set_color((255, 255, 255))  # white LEDs to illuminate the drawing area
        try:
            frames = iter(camera)
            for _ in range(LED_SETTLE_FRAMES):
                next(frames)
            self.leds_on_frame = process(next(frames))
        finally:
            self.leds.off()

    def isolate_colors(self, frame: np.ndarray) -> np.ndarray:
        """Return a mask of the drawn colors in the frame, isolating them from the background.

        A pixel is drawn when any channel differs from the blank reference by more than
        DIFF_THRESHOLD. The largest channel difference is used rather than grayscale, so a color
        with the same brightness as the background (e.g. yellow on white) is still found.
        """
        if self.leds_on_frame is None:
            raise RuntimeError(
                "ColorSampler must be calibrated before isolating colors."
            )

        diff = cv2.absdiff(frame, self.leds_on_frame).max(axis=2)
        return np.where(diff > self.DIFF_THRESHOLD, 255, 0).astype(np.uint8)

    def extract_colors(self, frame: np.ndarray, k: int = 5) -> np.ndarray:
        """Return up to `k` dominant drawn colors (uint8 BGR), most common first.

        Returns an empty (0, 3) array when nothing is drawn.

        FIXME: Consider returning the colors and a mask of of where they were found, so the caller can visualize the result.
        """
        mask = self.isolate_colors(frame)
        # Index with the mask rather than zeroing the background, so black ink is kept.
        pixels = frame[mask > 0]

        if len(pixels) == 0:
            return np.empty((0, 3), np.uint8)  # No colors found

        if len(pixels) > self.MAX_SAMPLE_PIXELS:
            pixels = self._rng.choice(pixels, self.MAX_SAMPLE_PIXELS, replace=False)

        return np.rint(dominant_colors(pixels, k=k)).astype(np.uint8)

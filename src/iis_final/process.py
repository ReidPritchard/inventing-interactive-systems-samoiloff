"""Functions for orchestrating the product/application pipeline."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from iis_final.color import dominant_colors, nearest_color, to_lab

# Frames to drop after changing the LEDs: the camera pipeline buffers a few frames that were
# exposed before the change.
LED_SETTLE_FRAMES = 10

WHITE = (255, 255, 255)

# Approximate sRGB encoding of the camera frames. Light combines as reflectance * illuminant only
# in linear light, so frames are linearized before dividing by the white reference.
GAMMA = 2.2
# 8-bit value -> linear light (0-1).
_TO_LINEAR = ((np.arange(256) / 255.0) ** GAMMA).astype(np.float32)
# Linear light quantized to _ENCODE_STEPS levels -> 8-bit value.
_ENCODE_STEPS = 4096
_TO_ENCODED = np.rint(
    255.0 * np.linspace(0.0, 1.0, _ENCODE_STEPS) ** (1 / GAMMA)
).astype(np.uint8)


def _linear(img: np.ndarray) -> np.ndarray:
    """8-bit gamma-encoded image to float32 linear light (0-1)."""
    return _TO_LINEAR[img]


def _encode(lin: np.ndarray) -> np.ndarray:
    """Linear light (clipped to 0-1) to an 8-bit gamma-encoded image."""
    idx = np.rint(np.clip(lin, 0.0, 1.0) * (_ENCODE_STEPS - 1)).astype(np.intp)
    return _TO_ENCODED[idx]


def capture(
    camera: Iterable[np.ndarray], leds, color: tuple[int, int, int]
) -> np.ndarray:
    """Return one frame exposed under the LEDs set to `color`; turns the LEDs off after.

    Drops LED_SETTLE_FRAMES first so the frame was exposed after the change.
    """
    leds.set_color(color)
    try:
        frames = iter(camera)
        for _ in range(LED_SETTLE_FRAMES):
            next(frames)
        return next(frames)
    finally:
        leds.off()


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
    # Light the drawing area white so it stands out from the background.
    corners = find_drawing_area(capture(camera, leds, WHITE))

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


class CalibratedColorSpace:
    """A representation of the LAB color space calibrated to the drawing area/led backlight.

    The LAB color space is perceptually uniform, so Euclidean distance in LAB corresponds to
    perceptual color difference. The main purpose of this class is to calculate what the RGB
    LED values are able to produce in LAB, so ideally our color calculations are accurate to
    what we are actually able to produce on the drawing area.

    Calibration first captures the blank drawing area under white LEDs. That white reference
    defines neutral: `normalize` divides a frame by it per pixel in linear light, so the blank
    area becomes white (8-bit Lab (255, 128, 128)) whatever the LEDs' tint, vignetting, or uneven
    LED coverage, and a drawn pixel becomes its color relative to the white backlight.

    We will almost always want to use the highest Lightness (L) value for the LED backlight,
    so calibration then lights the drawing area with the full-intensity LED colors at each end
    of the 'a' axis (green -a, magenta +a) and the 'b' axis (blue -b, yellow +b) and records
    what the camera sees, normalized by the white reference. The gamut is therefore relative to
    the white backlight, which sits at neutral. The 'L' axis is not calibrated.

    Values are 8-bit OpenCV Lab (a and b offset by 128, so 128 is neutral).
    """

    # Full-intensity LED colors (BGR) at each end of the a and b axes. In sRGB, green has the
    # lowest a and magenta the highest; blue has the lowest b and yellow the highest.
    A_MIN_LED = (0, 255, 0)  # green
    A_MAX_LED = (255, 0, 255)  # magenta (blue + red)
    B_MIN_LED = (255, 0, 0)  # blue
    # The LEDs struggle to produce a good yellow (full green + red looks green), so the +b end is
    # found by searching for the LED color closest to sRGB yellow, starting from B_MAX_LED (a
    # good yellow found by hand in local testing).
    B_MAX_LED = (0, 106, 255)  # yellow (green + some red)
    # sRGB yellow in CIE Lab (L* 0-100): the +b search target.
    YELLOW_LAB = np.array([97.14, -21.55, 94.48])
    # Search step sizes (LED channel units, 0-255), coarse to fine.
    SEARCH_STEPS = (64, 32, 16, 8, 4)

    # Linear-light level below which a white reference pixel is too dark to divide by (the dark
    # border the warp can include). normalize() makes those pixels white, so they never count
    # as drawn.
    MIN_WHITE = 0.02
    # Blur (Gaussian sigma, pixels) applied to the white reference so sensor noise does not end
    # up in the per-pixel gains.
    WHITE_BLUR_SIGMA = 3

    def __init__(self, leds):
        self.leds = leds

        # The processed blank drawing area under white LEDs, and the per-pixel gains derived
        # from it.
        self.white_frame = None
        self._gain = None
        self._dark = None

        # The A and B axes of the LAB color space
        self.a_min = None
        self.a_max = None

        self.b_min = None
        self.b_max = None
        # The LED color (BGR) found by the +b search: the LEDs' best yellow.
        self.b_max_led = None

    def calibrate(
        self, camera: Iterable[np.ndarray], process: Callable[[np.ndarray], np.ndarray]
    ) -> None:
        """Calibrate the LAB color space to the drawing area/led backlight.

        The drawing area must be blank. Captures the white reference first, then lights the
        drawing area with each axis-end LED color in turn. Each end of an axis is the median 'a'
        or 'b' of the normalized drawing area under that color; the median ignores the few
        pixels of dark border the warp can include. The +b end uses the LED color found by
        `_search_axis` (stored as `b_max_led`) rather than a fixed one.
        """
        self.white_frame = process(capture(camera, self.leds, WHITE))
        white = _linear(
            cv2.GaussianBlur(self.white_frame, (0, 0), self.WHITE_BLUR_SIGMA)
        )
        self._dark = white.max(axis=2) < self.MIN_WHITE
        self._gain = 1.0 / np.maximum(white, self.MIN_WHITE)

        # Calibrate A axis
        self.a_min = self._median_lab(camera, process, self.A_MIN_LED)[1]
        self.a_max = self._median_lab(camera, process, self.A_MAX_LED)[1]

        # Calibrate B axis
        self.b_min = self._median_lab(camera, process, self.B_MIN_LED)[2]
        self.b_max_led, b_max_lab = self._search_axis(
            camera, process, self.YELLOW_LAB, self.B_MAX_LED
        )
        self.b_max = b_max_lab[2]

    def _search_axis(
        self,
        camera: Iterable[np.ndarray],
        process: Callable[[np.ndarray], np.ndarray],
        target_lab: np.ndarray,
        start: tuple[int, int, int],
    ) -> tuple[tuple[int, int, int], np.ndarray]:
        """Find the LED color whose normalized drawing area is closest to `target_lab`.

        `target_lab` is CIE Lab (L* 0-100), so the distance is Delta E 1976. Pattern search from
        `start`: move one channel by +-step while that gets closer to the target, then shrink the
        step through SEARCH_STEPS. Each new color costs one capture (LED_SETTLE_FRAMES + 1
        frames); measurements are cached, so no color is captured twice. A full grid would need
        hundreds of captures. Finds a local optimum, which is why `start` should be close.

        Returns the best LED color (BGR) and its median 8-bit Lab. The LEDs are off after.
        """
        # 8-bit OpenCV Lab -> CIE Lab: L is scaled to 0-255, a and b are offset by 128.
        to_cie = np.array([100 / 255, 1.0, 1.0]), np.array([0.0, 128.0, 128.0])
        measured: dict[tuple[int, int, int], tuple[float, np.ndarray]] = {}

        def measure(color: tuple[int, int, int]) -> tuple[float, np.ndarray]:
            if color not in measured:
                lab = self._median_lab(camera, process, color)
                cie = lab * to_cie[0] - to_cie[1]
                measured[color] = (float(np.linalg.norm(cie - target_lab)), lab)
            return measured[color]

        best = tuple(int(c) for c in start)
        for step in self.SEARCH_STEPS:
            improved = True
            while improved:
                improved = False
                for channel in range(3):
                    for delta in (-step, step):
                        candidate = list(best)
                        candidate[channel] = int(
                            np.clip(candidate[channel] + delta, 0, 255)
                        )
                        candidate = tuple(candidate)
                        if measure(candidate)[0] < measure(best)[0]:
                            best = candidate
                            improved = True
        return best, measure(best)[1]

    def _median_lab(
        self,
        camera: Iterable[np.ndarray],
        process: Callable[[np.ndarray], np.ndarray],
        color: tuple[int, int, int],
    ) -> np.ndarray:
        """Median 8-bit Lab of the normalized drawing area lit by `color`; turns the LEDs off
        after."""
        frame = self.normalize(process(capture(camera, self.leds, color)))
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        return np.median(lab.reshape(-1, 3), axis=0)

    def normalize(self, frame: np.ndarray) -> np.ndarray:
        """Return the processed `frame` relative to the white reference (uint8 BGR).

        Each pixel is divided by the white reference in linear light, so the blank drawing area
        becomes white and a drawn pixel becomes its color relative to the white backlight.
        Pixels brighter than the reference clip to white.
        """
        if self._gain is None:
            raise RuntimeError(
                "CalibratedColorSpace must be calibrated before normalizing."
            )
        lin = _linear(frame) * self._gain
        lin[self._dark] = 1.0
        return _encode(lin)


@dataclass
class Palette:
    """The dominant drawn colors and where each was found.

    Colors are normalized (relative to the white backlight). Every drawn pixel is assigned to
    its perceptually closest color, so `labels` segments the drawing by color.
    """

    colors: np.ndarray  # (k, 3) uint8 BGR, most common first
    counts: np.ndarray  # (k,) drawn pixels assigned to each color
    labels: np.ndarray  # (H, W) int8 color index per pixel; -1 = not drawn

    @property
    def mask(self) -> np.ndarray:
        """uint8 mask of the drawn pixels (255 = drawn)."""
        return np.where(self.labels >= 0, 255, 0).astype(np.uint8)

    def region(self, i: int) -> np.ndarray:
        """uint8 mask of the pixels assigned to color `i` (255 = assigned)."""
        return np.where(self.labels == i, 255, 0).astype(np.uint8)


@dataclass
class Contrast:
    """How far each palette color is from the background in one frame.

    Colors are normalized BGR (relative to the white backlight); differences are in CIE Lab
    (L* 0-100), where Euclidean distance is Delta E 1976. Roughly: 1 is barely visible, 2-10
    is visible on close inspection, and above 10 the colors look clearly different. Lower
    conceals better. `delta_l` and `delta_ab` split Delta E into its lightness and chromatic
    (hue + chroma) parts: colored light can only shift both together, so a drawn color that
    differs mostly in lightness is hard to conceal.
    """

    background: np.ndarray  # (3,) uint8 BGR median of the undrawn pixels
    colors: np.ndarray  # (k, 3) uint8 BGR median of each palette color's region

    @property
    def background_lab(self) -> np.ndarray:
        return to_lab(self.background)[0]

    @property
    def colors_lab(self) -> np.ndarray:
        return to_lab(self.colors)

    @property
    def delta(self) -> np.ndarray:
        """(k, 3) CIE Lab difference (dL, da, db) of each color from the background."""
        return self.colors_lab - self.background_lab

    @property
    def delta_e(self) -> np.ndarray:
        return np.linalg.norm(self.delta, axis=1)

    @property
    def delta_l(self) -> np.ndarray:
        return np.abs(self.delta[:, 0])

    @property
    def delta_ab(self) -> np.ndarray:
        return np.hypot(self.delta[:, 1], self.delta[:, 2])


class ColorSampler:
    """Calibrated color sampler that isolates drawn colors from the background and LED illumination.

    Sample with the LEDs white (the same lighting as the color space's white reference, under the
    locked exposure). Frames are normalized by the color space, so the blank drawing area is
    white and drawn pixels are the ones that differ from white.
    """

    # Per-channel difference (0-255) from white, after normalizing, that counts as drawn.
    DIFF_THRESHOLD = 30
    # k-means runs every frame; a random subset of the drawn pixels keeps it fast on the Pi.
    MAX_SAMPLE_PIXELS = 2000

    def __init__(self, color_space: CalibratedColorSpace):
        self.color_space = color_space
        self._rng = np.random.default_rng(0)

    @staticmethod
    def difference(normalized: np.ndarray) -> np.ndarray:
        """Per-pixel difference (uint8 0-255) of a normalized frame from white.

        The largest channel difference is used rather than grayscale, so a color with the same
        brightness as the background (e.g. yellow on white) is still found.
        """
        return 255 - normalized.min(axis=2)

    def isolate_colors(self, frame: np.ndarray) -> np.ndarray:
        """Return a mask of the drawn colors in the processed frame.

        A pixel is drawn when, after normalizing, any channel differs from white by more than
        DIFF_THRESHOLD.
        """
        return self._mask(self.color_space.normalize(frame))

    def _mask(self, normalized: np.ndarray) -> np.ndarray:
        diff = self.difference(normalized)
        return np.where(diff > self.DIFF_THRESHOLD, 255, 0).astype(np.uint8)

    def _sample_palette(
        self, normalized: np.ndarray, k: int = 5, tolerance: float = 20.0
    ) -> Palette:
        """Return up to `k` dominant drawn colors in the normalized frame and where each is.

        k-means runs on a subsample of the drawn pixels; then every drawn pixel is assigned to
        its closest color. Colors no pixel is closest to are dropped, and the rest are ordered
        by their full pixel counts. Nothing drawn gives an empty palette (no colors, all -1).
        """
        drawn = self._mask(normalized) > 0
        labels = np.full(drawn.shape, -1, np.int8)
        # Index with the mask rather than zeroing the background, so black ink is kept.
        pixels = normalized[drawn]

        if len(pixels) == 0:
            return Palette(np.empty((0, 3), np.uint8), np.empty(0, np.intp), labels)

        sample = pixels
        if len(sample) > self.MAX_SAMPLE_PIXELS:
            sample = self._rng.choice(sample, self.MAX_SAMPLE_PIXELS, replace=False)
        colors = np.rint(dominant_colors(sample, k=k, tolerance=tolerance)).astype(
            np.uint8
        )

        nearest = nearest_color(pixels, colors)
        counts = np.bincount(nearest, minlength=len(colors))
        order = np.argsort(-counts, kind="stable")
        order = order[counts[order] > 0]
        rank = np.full(len(colors), -1, np.int8)  # old color index -> new index
        rank[order] = np.arange(len(order))
        labels[drawn] = rank[nearest]
        return Palette(colors[order], counts[order], labels)

    def extract_palette(
        self, frame: np.ndarray, k: int = 5, tolerance: float = 20.0
    ) -> Palette:
        """Return the dominant drawn colors in the processed frame and where each is.

        Uses k-means to find the dominant colors, then merges similar colors within `tolerance`
        (Lab distance). Then each color is replaced by the most "intense" pixel in its region:
        the one with the highest chroma (sqrt(a^2 + b^2) in Lab), regardless of lightness. The
        cluster mean is diluted by paper showing through and by edge pixels blended with the
        background, so it is less saturated than the ink.

        The goal is to find the most representative colors in the frame to attempt to match with the LED backlight later.
        """
        normalized = self.color_space.normalize(frame)
        palette = self._sample_palette(normalized, k=k, tolerance=tolerance)
        if len(palette.colors) == 0:
            return palette

        drawn = palette.labels >= 0
        pixels = normalized[drawn]
        labels = palette.labels[drawn]
        lab = to_lab(pixels)
        chroma = np.hypot(lab[:, 1], lab[:, 2])

        # Every region is non-empty: _sample_palette drops colors no pixel is assigned to.
        colors = palette.colors.copy()
        for i in range(len(colors)):
            region = np.flatnonzero(labels == i)
            colors[i] = pixels[region[chroma[region].argmax()]]
        return Palette(colors, palette.counts, palette.labels)

    def contrast(self, frame: np.ndarray, palette: Palette) -> Contrast:
        """Measure how far each palette color stands out from the background in `frame`.

        `palette` comes from `extract_palette` (sampled under white LEDs); `frame` is any
        processed frame of the same drawing, e.g. lit by a concealing LED color. The palette's
        regions stay fixed, so only the lighting changes between measurements. Both sides are
        measured in the frame itself, so the background need not be white: it is whatever the
        undrawn surface looks like under the current LEDs.

        Each region and the background are reduced to their per-channel median color (after
        normalizing), which ignores the edge pixels blended between ink and paper. Pixels too
        dark to normalize (the warp's border) are not background. With no background pixels
        left, the whole frame is used.
        """
        normalized = self.color_space.normalize(frame)
        background = (palette.labels < 0) & ~self.color_space._dark
        if not background.any():
            background = np.ones_like(background)
        colors = [
            np.median(normalized[palette.labels == i], axis=0)
            for i in range(len(palette.colors))
        ]
        return Contrast(
            np.median(normalized[background], axis=0).astype(np.uint8),
            np.array(colors, np.uint8).reshape(-1, 3),
        )

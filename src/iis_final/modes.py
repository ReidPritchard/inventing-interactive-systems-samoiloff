"""Interactive modes for main.py's menu: calibration plus live debug views.

A view is a generator that yields (image, summary) once per refresh. `run_view` shows each image
(or logs each summary with --no-display) until the user presses q in the window, presses Ctrl-C,
or the frame source ends. Every other key pressed in the window is sent back into the view as the
value of its yield (None when no key was pressed, and always None with --no-display), so a view
can be interactive. Every view sets the LEDs itself, so views can run in any order.
"""

import logging
import os
import re
import select
import sys
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import islice

import cv2
import numpy as np

from iis_final.camera import FrameSource
from iis_final.color import conceal_color, from_lab, to_lab
from iis_final.led import LEDStrip
from iis_final.process import (
    LED_SETTLE_FRAMES,
    CalibratedColorSpace,
    ColorSampler,
    Contrast,
    Palette,
    make_frame_processor,
)

log = logging.getLogger(__name__)

WINDOW = "IIS Samoiloff Effect"
# Process and show every Nth frame: over SSH X11 forwarding each imshow sends a full
# uncompressed image, and doing that every frame starves the camera on the Pi.
DISPLAY_EVERY = 5

WHITE = (255, 255, 255)

# Hardware test colors (BGR), each held for LED_TEST_HOLD refreshes.
LED_TEST_COLORS = {
    "white": WHITE,
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "off": (0, 0, 0),
}
LED_TEST_HOLD = 10
# Conceal and color map views key help, drawn on the image one line each.
CONCEAL_HELP = (
    "1-9: conceal N  0: none",
    "wasd: nudge LED b/a  c: reset",
    "space: white/conceal  r: resample",
    "q: back",
)
# CIE Lab change (Delta E) of the concealing LED color per w/a/s/d press, and each key's
# (a*, b*) direction, matching the a*b* plot: d is +a (red), w is +b (yellow).
CONCEAL_NUDGE_STEP = 5.0
CONCEAL_NUDGE = {
    ord("a"): (-1, 0),
    ord("d"): (1, 0),
    ord("w"): (0, 1),
    ord("s"): (0, -1),
}
# Width (pixels) of the conceal view's color/contrast table, and its text line height.
CONTRAST_PANEL_WIDTH = 300
CONTRAST_LINE = 16
# Width (pixels) of the color map view's L* strip.
L_STRIP_WIDTH = 48
# Color sampler view: starting k-means cluster count and merge tolerance (Lab distance), the
# tolerance change per +/- key press, and the key help drawn on the image one line each.
SAMPLER_K = 3
SAMPLER_TOLERANCE = 2.0
SAMPLER_TOLERANCE_STEP = 0.5
SAMPLER_HELP = ("1-9: k  +/-: tolerance", "q: back")
# Fixed 8-bit Lab lightness of the a*b* plane drawn by the color space view.
AB_PLANE_L = 180
# Pixels plotted per frame in the color space view.
AB_PLANE_SAMPLES = 2000

# Yields (image, summary); receives the key pressed in the window, or None.
View = Generator[tuple[np.ndarray, str], int | None, None]


@dataclass
class Session:
    """The opened hardware plus the calibration results every mode shares."""

    camera: FrameSource
    leds: LEDStrip
    display: bool
    # Set by calibrate(); main.py calibrates before showing the menu.
    process: Callable[[np.ndarray], np.ndarray] = field(init=False)
    color_space: CalibratedColorSpace = field(init=False)
    color_sampler: ColorSampler = field(init=False)
    _rng: np.random.Generator = field(
        init=False, default_factory=lambda: np.random.default_rng(0)
    )

    @property
    def calibrated(self) -> bool:
        """Whether calibrate() has run (main.py --skip-calibration starts without it)."""
        return hasattr(self, "color_sampler")

    def calibrate(self) -> None:
        """Locate the drawing area, then capture the white reference and map the LED gamut.

        The drawing area must be blank. Each step sets its own LED color and turns the LEDs off.
        """
        log.info("Calibrating: keep the drawing area blank")
        self.process = make_frame_processor(self.camera, self.leds)
        self.color_space = CalibratedColorSpace(self.leds)
        self.color_space.calibrate(self.camera, self.process)
        self.color_sampler = ColorSampler(self.color_space)
        cs = self.color_space
        log.info(
            "Calibrated: drawing area %dpx square, a in [%d, %d], b in [%d, %d] "
            "(8-bit Lab relative to white), yellow LED %s",
            cs.white_frame.shape[0],
            cs.a_min,
            cs.a_max,
            cs.b_min,
            cs.b_max,
            cs.b_max_led,
        )

    def frames(self, color=WHITE) -> Iterator[np.ndarray]:
        """Set the LEDs, drop the frames exposed before the change, then yield every
        DISPLAY_EVERYth frame (the ones between are dropped unprocessed)."""
        self.leds.set_color(color)
        for i, frame in enumerate(self.camera):
            if i >= LED_SETTLE_FRAMES and (i - LED_SETTLE_FRAMES) % DISPLAY_EVERY == 0:
                yield frame

    def capture(self, color) -> np.ndarray:
        """Return one frame exposed under `color`. Raises EOFError when the source ends."""
        frame = next(self.frames(color), None)
        if frame is None:
            raise EOFError("frame source ended")
        return frame


def run_view(session: Session, view: View) -> None:
    """Show (or log) each refresh of `view` until q, Ctrl-C, or the frame source ends.

    Other keys pressed in the window are sent into the view (see the module docstring).
    """
    key = None
    try:
        while True:
            image, summary = view.send(key)  # send(None) starts the generator
            key = None
            if not session.display:
                log.info("%s", summary)
                continue
            log.debug("%s", summary)
            cv2.imshow(WINDOW, image)
            pressed = cv2.waitKey(1) & 0xFF
            if pressed == ord("q"):
                break
            if pressed != 0xFF:  # 0xFF: no key pressed
                key = pressed
    except StopIteration:
        pass
    except KeyboardInterrupt:
        pass
    except EOFError:
        log.warning("Frame source ended")
    finally:
        view.close()
        if session.display:
            cv2.destroyWindow(WINDOW)
            cv2.waitKey(
                1
            )  # let HighGUI process the close before the menu blocks on input()


def swatches(colors, height: int) -> np.ndarray:
    """One solid column per BGR color, `height` tall; zero width when there are no colors."""
    width = max(1, height // 4)
    columns = [np.full((height, width, 3), np.rint(c), np.uint8) for c in colors]
    return np.hstack(columns) if columns else np.zeros((height, 0, 3), np.uint8)


#############
### Views ###
#############


def view_frame_processor(s: Session) -> View:
    """Raw frame beside the warped drawing area (scaled to the frame height)."""
    for frame in s.frames():
        processed = s.process(frame)
        h = frame.shape[0]
        image = np.hstack([frame, cv2.resize(processed, (h, h))])
        yield image, f"processed frame shape: {processed.shape}"


def view_calibration(s: Session) -> View:
    """White reference, live drawing area normalized by it, and the normalized area's difference
    from white as a heat map with the drawn-pixel threshold outlined: the normalized area should
    be white and the difference dark until you draw."""
    reference = s.color_space.white_frame
    for frame in s.frames():
        processed = s.process(frame)
        normalized = s.color_space.normalize(processed)
        diff = ColorSampler.difference(normalized)
        mask = s.color_sampler.isolate_colors(processed)
        heat = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(heat, contours, -1, (255, 255, 255), 1)
        drawn = 100.0 * np.count_nonzero(mask) / mask.size
        summary = (
            f"max diff {int(diff.max())}, {drawn:.1f}% of pixels above "
            f"threshold {ColorSampler.DIFF_THRESHOLD}"
        )
        yield np.hstack([reference, normalized, heat]), summary


def view_normalize(s: Session) -> View:
    """Live drawing area before and after normalizing by the white reference, beside the gain
    map: the per-pixel gain (mean over channels) as a heat map, red where the reference was dim
    (vignetting, uneven LEDs) and blue where it was bright. Pixels too dark to normalize (the
    warp's border) are black in the gain map; normalize() makes them white."""
    cs = s.color_space
    gain = cs._gain.mean(axis=2)
    valid = ~cs._dark
    lo, hi = (gain[valid].min(), gain[valid].max()) if valid.any() else (0.0, 1.0)
    scaled = np.rint(255 * (gain - lo) / max(hi - lo, 1e-6)).astype(np.uint8)
    gain_map = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    gain_map[cs._dark] = 0
    # Median gain per channel relative to the mean: the LED tint the normalization removes.
    tint = np.median(cs._gain[valid], axis=0) if valid.any() else np.ones(3)
    tint = tint / tint.mean()
    gain_summary = (
        f"gain {lo:.2f}-{hi:.2f} (x{hi / max(lo, 1e-6):.2f} across the area), "
        f"BGR tint correction {np.round(tint, 2).tolist()}, "
        f"{np.count_nonzero(cs._dark)} dark px"
    )

    for frame in s.frames():
        processed = s.process(frame)
        normalized = cs.normalize(processed)
        yield np.hstack([processed, normalized, gain_map]), gain_summary


def ab_plane() -> np.ndarray:
    """256x256 BGR image of the 8-bit Lab a*b* plane at lightness AB_PLANE_L.

    x is a (green to red), y is b with +b (yellow) at the top; neutral gray is at (128, 127).
    Out-of-gamut colors are clipped by the conversion.
    """
    a, b = np.meshgrid(np.arange(256), np.arange(255, -1, -1))
    lab = np.dstack([np.full_like(a, AB_PLANE_L), a, b]).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamut_plane(cs: CalibratedColorSpace) -> np.ndarray:
    """`ab_plane` with gray axes through neutral and the calibrated LED gamut as a white box."""
    plane = ab_plane()
    cv2.line(plane, (128, 0), (128, 255), (128, 128, 128), 1)
    cv2.line(plane, (0, 127), (255, 127), (128, 128, 128), 1)
    gamut = ((int(cs.a_min), 255 - int(cs.b_max)), (int(cs.a_max), 255 - int(cs.b_min)))
    cv2.rectangle(plane, *gamut, (255, 255, 255), 1)
    return plane


def view_colorspace(s: Session) -> View:
    """Normalized drawing area beside the a*b* plane with the calibrated LED gamut as a white box
    and its pixels as black dots: drawn colors outside the box cannot be matched by the LEDs.
    Both are relative to the white backlight, so the blank area sits at neutral."""
    cs = s.color_space
    plane = gamut_plane(cs)

    for frame in s.frames():
        processed = cs.normalize(s.process(frame))
        pixels = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        if len(pixels) > AB_PLANE_SAMPLES:
            pixels = s._rng.choice(pixels, AB_PLANE_SAMPLES, replace=False)
        hits = np.zeros((256, 256), np.uint8)
        hits[255 - pixels[:, 2], pixels[:, 1]] = 255
        hits = cv2.dilate(hits, np.ones((3, 3), np.uint8))
        image = plane.copy()
        image[hits > 0] = 0

        side = processed.shape[0]
        image = cv2.resize(image, (side, side), interpolation=cv2.INTER_NEAREST)
        a, b = pixels[:, 1], pixels[:, 2]
        summary = (
            f"pixels a in [{a.min()}, {a.max()}], b in [{b.min()}, {b.max()}]; "
            f"LED gamut a in [{cs.a_min}, {cs.a_max}], b in [{cs.b_min}, {cs.b_max}]"
        )
        yield np.hstack([processed, image]), summary


def view_color_sampler(s: Session) -> View:
    """Normalized drawing area, the color segmentation (each drawn pixel painted with the palette
    color it was assigned to, regions numbered), and the numbered palette swatches with each
    color's share of the drawn pixels. Colors are normalized, so they match the left image.

    Keys: 1-9 set k (the k-means cluster count), +/- change the merge tolerance (Lab distance)
    by SAMPLER_TOLERANCE_STEP. The current values are drawn on the left image and logged on
    change. With --no-display no keys arrive, so the defaults are used."""

    k = SAMPLER_K
    # Lab distance (Delta E 1976) within which palette colors are merged.
    tolerance = SAMPLER_TOLERANCE

    for frame in s.frames():
        processed = s.process(frame)
        normalized = s.color_space.normalize(processed)
        palette = s.color_sampler.extract_palette(processed, k=k, tolerance=tolerance)
        side = processed.shape[0]
        settings = f"k {k}  tolerance {tolerance:g}"
        outlined_text(normalized, settings, (4, 16), 0.4)
        for line, text in enumerate(reversed(SAMPLER_HELP)):
            outlined_text(normalized, text, (4, side - 8 - 16 * line), 0.4)
        image = np.hstack(
            [normalized, segmentation(palette), palette_swatches(palette, side)]
        )

        key = yield image, f"{settings}; drawn colors (BGR): {palette_summary(palette)}"
        if key is None:
            continue
        if ord("1") <= key <= ord("9"):
            k = key - ord("0")
        elif key in (ord("+"), ord("=")):
            tolerance += SAMPLER_TOLERANCE_STEP
        elif key == ord("-"):
            tolerance = max(0.0, tolerance - SAMPLER_TOLERANCE_STEP)
        else:
            continue
        log.info("Color sampler: k %d, tolerance %g", k, tolerance)


def view_leds(s: Session) -> View:
    """Hardware test: cycle the strip through LED_TEST_COLORS and report what the camera sees."""
    while True:
        for name, color in LED_TEST_COLORS.items():
            for frame in islice(s.frames(color), LED_TEST_HOLD):
                mean = np.rint(s.process(frame).reshape(-1, 3).mean(axis=0)).astype(int)
                image = frame.copy()
                cv2.putText(
                    image,
                    name,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2,
                )
                yield (
                    image,
                    f"LEDs {name} {color}: drawing area mean BGR {mean.tolist()}",
                )


def outlined_text(image: np.ndarray, text: str, origin, scale: float) -> None:
    """White text with a black outline, readable on any background, in place."""
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(
            image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness
        )


def outline_region(image: np.ndarray, region: np.ndarray) -> None:
    """Outline the 255 pixels of `region` in white over black, in place."""
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (0, 0, 0), 3)
    cv2.drawContours(image, contours, -1, (255, 255, 255), 1)


def palette_swatches(
    palette: Palette, height: int, selected: int | None = None
) -> np.ndarray:
    """`swatches` of the palette colors, numbered (1-based) at the top, each color's share of
    the drawn pixels at the bottom, and color `selected` (0-based) outlined."""
    image = swatches(palette.colors, height)
    width = max(1, height // 4)
    total = max(int(palette.counts.sum()), 1)
    for i, count in enumerate(palette.counts):
        x = i * width
        outlined_text(image, str(i + 1), (x + 4, 20), 0.6)
        outlined_text(image, f"{100 * count / total:.0f}%", (x + 2, height - 8), 0.4)
    if selected is not None:
        x = selected * width
        cv2.rectangle(image, (x, 0), (x + width - 1, height - 1), (255, 255, 255), 2)
        cv2.rectangle(image, (x + 2, 2), (x + width - 3, height - 3), (0, 0, 0), 1)
    return image


def segmentation(palette: Palette) -> np.ndarray:
    """Each drawn pixel painted with its palette color on dark gray, each color's largest
    region numbered (1-based) to match `palette_swatches`."""
    image = np.full((*palette.labels.shape, 3), 64, np.uint8)
    drawn = palette.labels >= 0
    image[drawn] = palette.colors[palette.labels[drawn]]
    for i in range(len(palette.colors)):
        n, _, stats, centroids = cv2.connectedComponentsWithStats(palette.region(i))
        if n > 1:
            largest = (
                1 + stats[1:, cv2.CC_STAT_AREA].argmax()
            )  # label 0 is the background
            x, y = np.rint(centroids[largest]).astype(int)
            outlined_text(image, str(i + 1), (x - 5, y + 6), 0.5)
    return image


def palette_summary(palette: Palette) -> str:
    total = max(int(palette.counts.sum()), 1)
    return (
        ", ".join(
            f"{i + 1}: {c.tolist()} {100 * n / total:.0f}%"
            for i, (c, n) in enumerate(zip(palette.colors, palette.counts))
        )
        or "none"
    )


@dataclass
class ConcealState:
    """One refresh of `conceal_loop`, shared by the conceal and color map views."""

    white: np.ndarray  # processed drawing area sampled under white LEDs
    palette: Palette  # drawn colors sampled from `white`
    white_contrast: Contrast  # each palette color vs the background under white
    selected: int  # 0-based palette color being concealed; -1 = none
    led: tuple[int, int, int]  # LED color (BGR) lighting `lit`
    nudge: tuple[float, float]  # CIE (a*, b*) offset added to the concealing color
    compare: bool  # space toggled: LEDs white, to compare against the concealing color
    lit: np.ndarray  # processed drawing area, live under `led`
    lit_contrast: Contrast  # each palette color vs the background under `led`

    @property
    def region(self) -> np.ndarray | None:
        """Mask of the selected color's pixels, or None when nothing is selected."""
        return self.palette.region(self.selected) if self.selected >= 0 else None

    def summary(self) -> str:
        led = (
            "white (compare)" if self.compare else f"{self.led} nudge a*b* {self.nudge}"
        )
        white, lit = self.white_contrast.delta_e, self.lit_contrast.delta_e
        colors = ", ".join(
            f"{'*' if i == self.selected else ''}{i + 1} {c.tolist()} {w:.1f} -> {l:.1f}"
            for i, (c, w, l) in enumerate(zip(self.palette.colors, white, lit))
        )
        return (
            f"LED {led}; Delta E vs background, white -> LED: {colors or 'none drawn'}"
        )


def conceal_loop(s: Session) -> Generator[ConcealState, int | None, None]:
    """Sample the drawn colors under white LEDs, then light the area with the color that
    conceals the selected one, measuring every drawn color's contrast with the background under
    white (once per sample) and under the LEDs (every refresh).

    Receives the key pressed in the window (see `view_conceal`) and yields one ConcealState per
    refresh. Every handled key relights the area, dropping LED_SETTLE_FRAMES frames. With
    --no-display no keys arrive: it samples once and conceals the most common color.
    """
    choice = 1  # 1-based color to conceal; 0 = none
    nudge = np.zeros(2)
    compare = False
    resample = True
    while True:
        if resample:
            white = s.process(s.capture(WHITE))
            palette = s.color_sampler.extract_palette(white)
            white_contrast = s.color_sampler.contrast(white, palette)
            resample = False

        # The selection is kept across resamples, clamped to the colors found.
        selected = min(choice, len(palette.colors)) - 1  # 0-based; -1 = none
        if compare or selected < 0:
            led = WHITE  # comparing, or nothing selected or drawn: nothing to conceal
        else:
            target = to_lab(conceal_color(palette.colors[selected]))[0]
            target[1:] += nudge
            led = tuple(int(c) for c in np.rint(from_lab(target)[0]))

        for frame in s.frames(led):
            lit = s.process(frame)
            key = yield ConcealState(
                white,
                palette,
                white_contrast,
                selected,
                led,
                (float(nudge[0]), float(nudge[1])),
                compare,
                lit,
                s.color_sampler.contrast(lit, palette),
            )
            if key is None:
                continue
            if key == ord("r"):
                resample = True
            elif ord("0") <= key <= ord("9"):
                new = key - ord("0")
                if min(new, len(palette.colors)) - 1 != selected:
                    nudge[:] = 0  # the nudge was for the previous color
                choice = new
            elif key in CONCEAL_NUDGE:
                nudge += CONCEAL_NUDGE_STEP * np.array(CONCEAL_NUDGE[key])
            elif key == ord("c"):
                nudge[:] = 0
            elif key == ord(" "):
                compare = not compare
            else:
                continue
            log.info(
                "Conceal: color %d, nudge a*b* %s, compare %s", choice, nudge, compare
            )
            break  # relight with the new settings


def _conceal_view(
    s: Session, render: Callable[[Session, ConcealState], np.ndarray]
) -> View:
    """Drive `conceal_loop`, drawing each refresh with `render`."""
    loop = conceal_loop(s)
    try:
        state = next(loop)
        while True:
            key = yield render(s, state), state.summary()
            state = loop.send(key)
    finally:
        loop.close()


def view_conceal(s: Session) -> View:
    """Conceal a sampled color and show how well it worked (see `conceal_loop`).

    Shows the area sampled under white and live under the LEDs, both with the selected color's
    region outlined; the numbered drawn color swatches with their share of the drawn pixels
    (the selected one outlined); the LED color swatch; and `contrast_panel`.

    Keys: 1-9 selects the color to conceal, 0 selects none (white LEDs). w/s and a/d nudge the
    concealing LED color along b* and a* by CONCEAL_NUDGE_STEP (CIE Lab), c resets the nudge.
    Space toggles the LEDs between white and the concealing color for comparison. r resamples
    the drawn colors (flashing the LEDs white).
    """
    return _conceal_view(s, _render_conceal)


def view_color_map(s: Session) -> View:
    """The conceal view's colors in the application's color space (same keys as `view_conceal`).

    Shows the live area under the LEDs; the a*b* plane with the calibrated LED gamut (white box);
    and an L* strip. All colors are normalized (relative to the white backlight), so the blank
    area under white sits at neutral. On the plane, each drawn color (numbered) and the background
    (square) is plotted as its median color under white (small) joined to under the LEDs (large);
    the selected color is ringed. The x is the LED color as set, read as sRGB: where the LEDs
    would be if the camera and LEDs agreed. Concealing works when a color's large marker lands on
    the background's, and its L* tick matches the background's.
    """
    return _conceal_view(s, _render_color_map)


def _render_conceal(s: Session, state: ConcealState) -> np.ndarray:
    side = state.white.shape[0]
    white, lit = state.white.copy(), state.lit.copy()
    region = state.region
    if region is not None:
        outline_region(white, region)
        outline_region(lit, region)
    outlined_text(white, "sampled under white", (4, 16), 0.4)
    live = "live: white (space to conceal)" if state.compare else "live: concealing"
    outlined_text(lit, live, (4, 16), 0.4)
    for line, text in enumerate(reversed(CONCEAL_HELP)):
        outlined_text(white, text, (4, side - 8 - 16 * line), 0.4)
    selected = state.selected if state.selected >= 0 else None
    return np.hstack(
        [
            white,
            lit,
            palette_swatches(state.palette, side, selected),
            swatches([state.led], side),
            contrast_panel(state, side),
        ]
    )


def _lab_text(lab: np.ndarray) -> str:
    return f"{lab[0]:.0f} {lab[1]:+.0f} {lab[2]:+.0f}"


def contrast_panel(state: ConcealState, height: int) -> np.ndarray:
    """Table of the LED color, then the background and each drawn color with swatches of its
    median color under white and under the LEDs, its Delta E from the background under each
    (with the lightness and chromatic parts under the LEDs), and its CIE Lab under each. The
    selected color is marked >. Rows that do not fit are dropped."""
    image = np.full((height, CONTRAST_PANEL_WIDTH, 3), 32, np.uint8)
    wc, lc = state.white_contrast, state.lit_contrast
    w_lab, l_lab = wc.colors_lab, lc.colors_lab
    w_de, l_de, l_dl, l_dab = wc.delta_e, lc.delta_e, lc.delta_l, lc.delta_ab

    # (text, (white swatch, LED swatch) or None); rows with swatches are indented past them.
    rows: list[tuple[str, tuple | None]] = [
        (f"LED {'white (compare)' if state.compare else state.led}", None),
        (f"nudge a* {state.nudge[0]:+g} b* {state.nudge[1]:+g}", None),
        ("Delta E vs background: white -> LED", None),
        (
            f"bg  Lab {_lab_text(wc.background_lab)} -> {_lab_text(lc.background_lab)}",
            (wc.background, lc.background),
        ),
    ]
    if len(w_de):
        weights = state.palette.counts
        rows.append(
            (
                f"mean dE {np.average(w_de, weights=weights):.1f} -> "
                f"{np.average(l_de, weights=weights):.1f}",
                None,
            )
        )
    for i in range(len(w_de)):
        mark = ">" if i == state.selected else " "
        rows.append(
            (
                f"{mark}{i + 1} dE {w_de[i]:.1f} -> {l_de[i]:.1f} "
                f"(L {l_dl[i]:.1f} ab {l_dab[i]:.1f})",
                (wc.colors[i], lc.colors[i]),
            )
        )
        rows.append((f"    Lab {_lab_text(w_lab[i])} -> {_lab_text(l_lab[i])}", ()))

    for n, (text, pair) in enumerate(rows):
        y = CONTRAST_LINE * (n + 1)
        if y > height - 4:
            break
        x = 4
        if pair is not None:
            for j, color in enumerate(pair):
                corner = (4 + 14 * j, y - 10)
                cv2.rectangle(image, corner, (corner[0] + 11, y + 1), (0, 0, 0), -1)
                cv2.rectangle(
                    image,
                    (corner[0] + 1, y - 9),
                    (corner[0] + 10, y),
                    np.asarray(color).tolist(),
                    -1,
                )
            x = 36
        cv2.putText(
            image,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return image


def _marker(
    image, center, color, radius: int, square: bool = False, ring: bool = False
):
    """A filled circle (or square) in `color` with a black outline, white-ringed if `ring`."""
    layers = [(radius + 1, (0, 0, 0)), (radius, np.asarray(color).tolist())]
    if ring:
        layers.insert(0, (radius + 4, (255, 255, 255)))
    x, y = center
    for r, c in layers:
        if square:
            cv2.rectangle(image, (x - r, y - r), (x + r, y + r), c, -1)
        else:
            cv2.circle(image, center, r, c, -1, cv2.LINE_AA)


def _render_color_map(s: Session, state: ConcealState) -> np.ndarray:
    side = state.lit.shape[0]
    lit = state.lit.copy()
    region = state.region
    if region is not None:
        outline_region(lit, region)
    for line, text in enumerate(reversed(CONCEAL_HELP)):
        outlined_text(lit, text, (4, side - 8 - 16 * line), 0.4)

    wc, lc = state.white_contrast, state.lit_contrast
    # (label, Lab under white, Lab under LED, BGR under white, BGR under LED, selected)
    points = [
        (
            "bg",
            wc.background_lab,
            lc.background_lab,
            wc.background,
            lc.background,
            False,
        )
    ]
    w_lab, l_lab = wc.colors_lab, lc.colors_lab
    for i in range(len(wc.colors)):
        points.append(
            (
                str(i + 1),
                w_lab[i],
                l_lab[i],
                wc.colors[i],
                lc.colors[i],
                i == state.selected,
            )
        )

    # 8-bit Lab plane (a and b offset by 128, +b up), scaled to `side`.
    scale = side / 256
    plane = cv2.resize(
        gamut_plane(s.color_space), (side, side), interpolation=cv2.INTER_NEAREST
    )

    def at(lab) -> tuple[int, int]:
        return int(round((lab[1] + 128) * scale)), int(round((127 - lab[2]) * scale))

    led_at = at(to_lab(state.led)[0])
    cv2.drawMarker(plane, led_at, (0, 0, 0), cv2.MARKER_TILTED_CROSS, 16, 4)
    cv2.drawMarker(plane, led_at, state.led, cv2.MARKER_TILTED_CROSS, 16, 2)
    for _, w, l, *_ in points:
        cv2.line(plane, at(w), at(l), (0, 0, 0), 3, cv2.LINE_AA)
        cv2.line(plane, at(w), at(l), (255, 255, 255), 1, cv2.LINE_AA)
    for label, w, l, w_bgr, l_bgr, selected in points:
        square = label == "bg"
        _marker(plane, at(w), w_bgr, 3, square)
        _marker(plane, at(l), l_bgr, 6, square, ring=selected)
        x, y = at(l)
        outlined_text(plane, label, (x + 9, y + 4), 0.4)
    outlined_text(plane, "small: white  large: LED  x: LED set", (4, 16), 0.4)

    return np.hstack([lit, plane, l_strip(points, side)])


def l_strip(points, height: int) -> np.ndarray:
    """L* as a gray ramp (100 at the top, 0 at the bottom) with a labeled tick per point in
    its color: under white on the left half, under the LEDs on the right."""
    lightness = np.linspace(100, 0, height)
    ramp = from_lab(np.stack([lightness, 0 * lightness, 0 * lightness], axis=1))
    strip = np.repeat(np.rint(ramp).astype(np.uint8)[:, None, :], L_STRIP_WIDTH, axis=1)
    strip = np.ascontiguousarray(strip)
    half = L_STRIP_WIDTH // 2
    for label, w, l, w_bgr, l_bgr, _ in points:
        for x0, lab, bgr in ((0, w, w_bgr), (half, l, l_bgr)):
            y = int(round((100 - lab[0]) / 100 * (height - 1)))
            cv2.rectangle(
                strip, (x0 + 10, y - 2), (x0 + half - 2, y + 2), (0, 0, 0), -1
            )
            cv2.rectangle(
                strip,
                (x0 + 11, y - 1),
                (x0 + half - 3, y + 1),
                np.asarray(bgr).tolist(),
                -1,
            )
            outlined_text(strip, label[0], (x0 + 1, y + 4), 0.3)
    outlined_text(strip, "W", (4, 14), 0.4)
    outlined_text(strip, "LED", (half, 14), 0.35)
    return strip


#############
### Modes ###
#############


SET_LEDS_HELP = """\
  R G B          set the unlocked channels (0-255, space or comma separated)
  r=200          set one channel
  g+10 / b-5     nudge one channel
  lock r         lock a channel (set, nudge and sweep leave it alone); unlock r
  anim g [LO HI [SECONDS]]
                 sweep one channel LO -> HI -> LO (default 0 255 over 4 s);
                 Ctrl-C stops and keeps the current value
  anim rg [LO HI [SECONDS]]
                 crossfade two channels: g sweeps as above while r does the
                 opposite (HI -> LO -> HI), so the color cycles red -> green
                 while sweeping: space pauses/resumes, . and , step forward and
                 back ANIMATE_STEP values (pausing first), q or Ctrl-C stops
  ?              this help
  blank or q     back to the menu"""
# LED updates per second while sweeping a channel, and the channel change per step key press.
ANIMATE_RATE = 30
ANIMATE_STEP = 5


@contextmanager
def _single_keys() -> Iterator[Callable[[float], str | None]]:
    """Read single key presses from the terminal without Enter (cbreak mode, restored on exit).

    Yields `read_key(timeout)`: waits up to `timeout` seconds and returns the key, or None.
    When stdin is not a terminal (piped input), no keys arrive and it only waits.
    """
    if not sys.stdin.isatty():
        yield lambda timeout: time.sleep(timeout)
        return

    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    tty.setcbreak(fd)  # Ctrl-C still raises KeyboardInterrupt in cbreak mode

    def read_key(timeout: float) -> str | None:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        # os.read, not sys.stdin.read: a buffered read could swallow keys select() then misses.
        return os.read(fd, 1).decode(errors="replace") if ready else None

    try:
        yield read_key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def set_leds(s: Session) -> None:
    """Type commands to set the LEDs: a whole RGB color, one channel, nudges, channel locks, and
    a sweep of one channel or a crossfade between two (see SET_LEDS_HELP). Leaves on a blank line, q, or Ctrl-D/Ctrl-C. The
    LEDs keep the last color after leaving; every view sets its own color when it starts."""
    rgb = [0, 0, 0]
    locked: set[int] = set()
    channels = "rgb"

    def apply() -> None:
        r, g, b = rgb
        s.leds.set_color((b, g, r))  # LEDs take BGR

    def channel(name: str) -> int:
        if len(name) != 1 or name not in channels:
            raise ValueError(f"unknown channel {name!r}: use r, g, or b")
        return channels.index(name)

    def unlocked(name: str) -> int:
        i = channel(name)
        if i in locked:
            raise ValueError(f"{name} is locked; 'unlock {name}' first")
        return i

    def animate(names: str, args: list[str]) -> None:
        """Sweep the channels in `names`: the last follows a triangle wave LO -> HI -> LO, and
        a first of two follows its mirror image HI -> LO -> HI."""
        if len(names) not in (1, 2) or len(set(names)) != len(names):
            raise ValueError("anim takes one channel or two different ones, e.g. g or rg")
        sweep = [unlocked(name) for name in names]
        lo, hi, period = 0, 255, 4.0
        if len(args) >= 2:
            lo, hi = (int(v) for v in args[:2])
        if len(args) >= 3:
            period = float(args[2])
        if not (0 <= lo <= 255 and 0 <= hi <= 255 and period > 0):
            raise ValueError("LO and HI must be 0-255 and SECONDS positive")
        print(
            f"Sweeping {names} {lo}-{hi} every {period:g} s. "
            f"space: pause  . / ,: step {ANIMATE_STEP}  q or Ctrl-C: stop"
        )
        # A full cycle (phase 0 -> 1) moves the channel LO -> HI -> LO, so one step of
        # ANIMATE_STEP values is this much phase.
        phase_step = ANIMATE_STEP / (2 * max(abs(hi - lo), 1))
        phase, paused = 0.0, False
        last = time.monotonic()
        try:
            with _single_keys() as read_key:
                while True:
                    wave = 1 - abs(2 * phase - 1)  # triangle wave 0 -> 1 -> 0
                    rgb[sweep[-1]] = round(lo + (hi - lo) * wave)
                    if len(sweep) == 2:
                        rgb[sweep[0]] = round(lo + (hi - lo) * (1 - wave))
                    apply()
                    state = "paused " if paused else ""
                    print(f"\r  rgb {tuple(rgb)} {state}   ", end="", flush=True)

                    key = read_key(1 / ANIMATE_RATE)
                    now = time.monotonic()
                    if not paused:
                        phase += (now - last) / period
                    last = now
                    if key == "q":
                        break
                    if key == " ":
                        paused = not paused
                    elif key in (".", ","):
                        paused = True
                        phase += phase_step if key == "." else -phase_step
                    phase %= 1.0
        except KeyboardInterrupt:
            pass
        print()

    print("Set the LEDs. ? for help.")
    while True:
        lock_note = f" locked {''.join(channels[i] for i in sorted(locked))}" if locked else ""
        try:
            line = input(f"rgb {tuple(rgb)}{lock_note}> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line in ("", "q"):
            return
        if line == "?":
            print(SET_LEDS_HELP)
            continue
        words = line.replace(",", " ").split()
        try:
            if words[0] in ("lock", "unlock") and len(words) == 2:
                i = channel(words[1])
                (locked.add if words[0] == "lock" else locked.discard)(i)
                continue
            if words[0] == "anim" and len(words) >= 2:
                animate(words[1], words[2:])
            elif match := re.fullmatch(r"([rgb])\s*([=+-])\s*(\d+)", line):
                name, op, value = match.groups()
                i = unlocked(name)
                value = int(value)
                new = value if op == "=" else rgb[i] + (value if op == "+" else -value)
                rgb[i] = int(np.clip(new, 0, 255))
            elif len(words) == 3:
                values = [int(v) for v in words]
                if not all(0 <= v <= 255 for v in values):
                    raise ValueError("each value must be 0-255")
                for i, v in enumerate(values):
                    if i not in locked:
                        rgb[i] = v
            else:
                raise ValueError(f"unknown command {line!r}; ? for help")
        except ValueError as error:
            print(error)
            continue
        apply()
        log.info("LEDs set to RGB %s", tuple(rgb))


# Full red, green, blue (BGR), and the hold time per color: start, limits, and +/- factor.
RGB_CYCLE = (("red", (0, 0, 255)), ("green", (0, 255, 0)), ("blue", (255, 0, 0)))
RGB_CYCLE_HOLD = 1.0
RGB_CYCLE_HOLD_RANGE = (0.05, 10.0)
RGB_CYCLE_SPEEDUP = 1.5


def rgb_cycle(s: Session) -> None:
    """Cycle the LEDs through full red, green and blue. Single keys: + / - speed up / slow down,
    space pauses, . / , step to the next / previous color (pausing first), q or Ctrl-C stops."""
    hold, index, paused = RGB_CYCLE_HOLD, 0, False
    print("space: pause  + / -: faster / slower  . / ,: step  q or Ctrl-C: stop")
    try:
        with _single_keys() as read_key:
            while True:
                name, color = RGB_CYCLE[index]
                s.leds.set_color(color)
                state = "paused" if paused else f"{hold:.2f} s per color"
                print(f"\r  {name:<5} {state:<20}", end="", flush=True)

                # Wait out the hold, but react to keys at once; any key redraws the status.
                deadline = time.monotonic() + hold
                while (key := read_key(1 / ANIMATE_RATE)) is None:
                    if not paused and time.monotonic() >= deadline:
                        index = (index + 1) % len(RGB_CYCLE)
                        break
                if key == "q":
                    break
                if key == " ":
                    paused = not paused
                elif key in ("+", "="):
                    hold = max(hold / RGB_CYCLE_SPEEDUP, RGB_CYCLE_HOLD_RANGE[0])
                elif key in ("-", "_"):
                    hold = min(hold * RGB_CYCLE_SPEEDUP, RGB_CYCLE_HOLD_RANGE[1])
                elif key in (".", ","):
                    paused = True
                    index = (index + (1 if key == "." else -1)) % len(RGB_CYCLE)
    except KeyboardInterrupt:
        pass
    print()


def _show(view: Callable[[Session], View]) -> Callable[[Session], None]:
    return lambda s: run_view(s, view(s))


# Modes that work before calibration; every other mode needs Session.calibrate() first.
NO_CALIBRATION = {"calibrate", "set_leds", "rgb_cycle"}

# Menu entries in display order: name -> (description, handler).
MODES: dict[str, tuple[str, Callable[[Session], None]]] = {
    "calibrate": (
        "re-run calibration (clear the drawing area first)",
        Session.calibrate,
    ),
    "frame_processor": (
        "raw frame beside the warped drawing area",
        _show(view_frame_processor),
    ),
    "calibration": (
        "blank reference vs live drawing area difference",
        _show(view_calibration),
    ),
    "normalize": (
        "live area before/after white normalization, and the gain map",
        _show(view_normalize),
    ),
    "colorspace": (
        "live pixels on the a*b* plane vs the LED gamut",
        _show(view_colorspace),
    ),
    "color_sampler": (
        "dominant drawn colors and where each is: 1-9 k, +/- tolerance",
        _show(view_color_sampler),
    ),
    "leds": ("cycle the LEDs through test colors", _show(view_leds)),
    "set_leds": ("type RGB colors, nudge, lock or sweep channels (? for help)", set_leds),
    "rgb_cycle": ("cycle full red, green, blue: +/- speed, space pause, . / , step", rgb_cycle),
    "conceal": (
        "conceal a sampled color; contrast under white vs the LEDs (keys on screen)",
        _show(view_conceal),
    ),
    "color_map": (
        "conceal, plotting LED, background and drawn colors on the a*b* plane and L*",
        _show(view_color_map),
    ),
}

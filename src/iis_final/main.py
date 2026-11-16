import argparse
import logging

import cv2
import numpy as np

from iis_final.camera import FrameSource
from iis_final.led import LEDStrip
from iis_final.process import ColorSampler, make_frame_processor

log = logging.getLogger(__name__)

WINDOW = "IIS Samoiloff Effect"
# Redraw the preview window every Nth frame: over SSH X11 forwarding each imshow sends a full
# uncompressed image, and doing that every frame starves the camera on the Pi.
DISPLAY_EVERY = 5


def annotate(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    colors: np.ndarray,
    conceal_colors: np.ndarray,
) -> None:
    """Draw the sampled box and, per dominant color, its swatch beside its concealing color."""
    x0, y0, x1, y1 = box
    cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 2)
    for i, (color, concealer) in enumerate(zip(colors, conceal_colors)):
        top, bottom = 10 + i * 60, 70 + i * 60
        cv2.rectangle(frame, (10, top), (70, bottom), np.rint(color).tolist(), -1)
        cv2.rectangle(frame, (80, top), (140, bottom), np.rint(concealer).tolist(), -1)


def preview(
    frame: np.ndarray, roi: np.ndarray, concealed_frames: list[np.ndarray]
) -> np.ndarray:
    """Stack the frame above a strip of the original ROI followed by each concealed ROI."""
    strip = np.hstack([roi, *concealed_frames])
    width = frame.shape[1]
    height = max(1, round(strip.shape[0] * width / strip.shape[1]))
    strip = cv2.resize(strip, (width, height), interpolation=cv2.INTER_NEAREST)
    return np.vstack([frame, strip])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Show camera frames, optionally sampling the color at the center."
    )
    parser.add_argument(
        "source",
        nargs="?",
        default="0",
        help="camera index, 'picam', video file, or image (default: 0)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="log results instead of opening a window (headless)",
    )
    parser.add_argument(
        "--color",
        action="store_true",
        help="measure the mean color of a center box and convert it to Lab",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    # Created here, not at import, so importing this module does not touch the hardware.
    leds = LEDStrip(num_leds=200, data_pin=10)
    try:
        leds.set_brightness(0.1)  # dim the LEDs so they don't overwhelm the camera

        with FrameSource(args.source) as camera:
            # Lock with the LEDs on so the camera isn't overexposed when the LEDs are on
            leds.set_color((255, 255, 255))  # white LEDs to illuminate the drawing area
            camera.lock_exposure()
            # leds.off()  # turn off the LEDs so the camera sees only the drawing area

            frame_processor = make_frame_processor(camera, leds)

            # TEMPORARY:
            # Preview the frame_processor
            # frame = next(iter(camera))
            # processed = frame_processor(frame)
            # if not args.no_display:
            #     # Full frame on the left, processed square (scaled to the frame height) on the right.
            #     h = frame.shape[0]
            #     cv2.imshow(WINDOW, np.hstack([frame, cv2.resize(processed, (h, h))]))
            #     cv2.waitKey(0)  # hold the window until any key is pressed
            #     cv2.destroyAllWindows()

            # Calibrate with the drawing area blank: the reference is the processed frame.
            color_sampler = ColorSampler(leds)
            color_sampler.calibrate(camera, frame_processor)

            # TEMPORARY:
            # Preview just the color sampler
            # On repeat, resample the drawing area and display the found colors
            # Sample with the LEDs white: the same lighting as the calibration reference.
            leds.set_color((255, 255, 255))
            for i, frame in enumerate(camera):
                processed = frame_processor(frame)
                colors = color_sampler.extract_colors(processed)
                if args.no_display:
                    log.info("drawn colors (BGR): %s", colors.tolist())
                    continue

                if i % DISPLAY_EVERY:
                    continue

                # Processed square with one swatch column per found color on its right.
                side = processed.shape[0]
                swatches = [
                    np.full((side, side // 4, 3), color, np.uint8) for color in colors
                ]
                cv2.imshow(WINDOW, np.hstack([processed, *swatches]))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if not args.no_display:
                cv2.destroyAllWindows()

    finally:
        leds.close()  # turn off the LED strip and release SPI, even on error or early exit

    return 0

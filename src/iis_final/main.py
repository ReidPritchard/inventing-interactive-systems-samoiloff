import argparse
import logging

import cv2

from iis_final.camera import FrameSource
from iis_final.led import LEDStrip, NullLEDStrip
from iis_final.modes import MODES, NO_CALIBRATION, Session

log = logging.getLogger(__name__)


def choose_mode() -> str | None:
    """Print the menu and return the chosen mode name, or None to quit."""
    names = list(MODES)
    print()
    for i, name in enumerate(names, 1):
        print(f"{i}: {name:<16} {MODES[name][0]}")
    print("q: quit")
    while True:
        try:
            choice = input("mode (number or name)> ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if choice == "q":
            return None
        if choice in MODES:
            return choice
        if choice.isdigit() and 1 <= int(choice) <= len(names):
            return names[int(choice) - 1]
        print(f"Invalid choice {choice!r}. Try again.")


###############################################
### Main Program Entry Point!! Whoot Whoot! ###
###############################################


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate the drawing area, then pick calibration and debug views from a menu."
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
        "--no-leds",
        action="store_true",
        help="run without an LED strip (laptop): LED commands do nothing",
    )
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help="start at the menu without calibrating (only calibrate and set_leds work until "
        "the calibrate mode runs)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="log at DEBUG level (also logs each view refresh when displaying)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # picamera2 logs every frame request ("Execute job: ...") at DEBUG, which floods --debug.
    logging.getLogger("picamera2").setLevel(logging.INFO)
    log.info("Application starting with source %s", args.source)

    # Created here, not at import, so importing this module does not touch the hardware.
    leds = NullLEDStrip() if args.no_leds else LEDStrip(num_leds=200, data_pin=10)
    try:
        leds.set_brightness(1)  # dim the LEDs so they don't overwhelm the camera

        with FrameSource(args.source) as camera:
            # Lock with the LEDs on so the camera isn't overexposed when the LEDs are on
            leds.set_color((255, 255, 255))
            camera.lock_exposure()

            session = Session(camera, leds, display=not args.no_display)
            if args.skip_calibration:
                log.info(
                    "Skipping calibration: run the calibrate mode before the views"
                )
            else:
                session.calibrate()

            # In views, q in the window (or Ctrl-C) returns to the menu.
            while (name := choose_mode()) is not None:
                if name not in NO_CALIBRATION and not session.calibrated:
                    print(f"{name} needs calibration: run the calibrate mode first.")
                    continue
                log.info("Entering mode %s", name)
                MODES[name][1](session)
                log.info("Left mode %s", name)
            log.info("Exiting")

    finally:
        if not args.no_display:
            cv2.destroyAllWindows()

        leds.close()  # turn off the LED strip and release SPI, even on error or early exit

    return 0

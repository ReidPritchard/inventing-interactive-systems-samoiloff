"""Frame sources. Every frame is a BGR uint8 array (OpenCV convention)."""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    # picamera2 is installed via apt on Raspberry Pi OS, not pip; import at runtime only when used.
    from picamera2 import Picamera2


class FrameSource:
    """A frame source that can be opened, closed, and iterated over.

    source: "picam" (Pi camera module via picamera2), a camera index like "0",
    a video file path, or a still image path (yielded once).
    """

    def __init__(self, source: str):
        self.source = source
        self._cap: cv2.VideoCapture | None = None
        self._picam: Picamera2 | None = None

    def __enter__(self) -> "FrameSource":
        try:
            if self.source == "picam":
                from picamera2 import Picamera2

                self._picam = Picamera2()
                # "RGB888" is stored B,G,R in memory, which matches OpenCV's BGR order.
                # cam.configure(cam.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)}))
                self._picam.configure(
                    self._picam.create_preview_configuration(
                        # 16:9 to match the raw mode; a 4:3 main stream makes libcamera crop the sides.
                        main={"format": "RGB888", "size": (768, 432)},
                        # IMX708 2x2-binned mode: full sensor FOV at 56 fps. The 1536x864 mode is a
                        # center crop (2/3 of each axis), so it narrows the FOV.
                        raw={"size": (2304, 1296)},
                    )
                )
                self._picam.start()
            else:
                self._cap = cv2.VideoCapture(
                    int(self.source) if self.source.isdigit() else self.source
                )
                if not self._cap.isOpened():
                    raise RuntimeError(f"cannot open video source {self.source!r}")
        except BaseException:
            # __exit__ does not run when __enter__ raises, so release a half-opened device here.
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._picam is not None:
            self._picam.close()
            self._picam = None

    def __iter__(self) -> Iterator[np.ndarray]:
        if self._cap is not None:
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    return
                yield frame
        elif self._picam is not None:
            while True:
                yield self._picam.capture_array()
        else:
            raise RuntimeError("FrameSource must be opened before iterating.")

    def lock_exposure(self, settle_frames: int = 60) -> None:
        """Let auto exposure and auto white balance converge, then freeze them.

        Call this under the lighting the locked values should hold for. Afterwards the camera no
        longer compensates for scene changes (e.g. the LED backlight changing color).
        No-op for video files and still images.
        """
        if self._picam is not None:
            # Enable auto exposure and auto white balance, let them settle, then freeze the values.
            self._picam.set_controls(
                {
                    "AeEnable": True,
                    "AwbEnable": True,
                }
            )

            for _ in range(settle_frames):
                self._picam.capture_array()
            md = self._picam.capture_metadata()

            self._picam.set_controls(
                {
                    "AeEnable": False,
                    "AwbEnable": False,
                    "ExposureTime": md["ExposureTime"],
                    "AnalogueGain": md["AnalogueGain"],
                    "ColourGains": md["ColourGains"],
                }
            )
            # Controls take effect a few frames after set_controls; drop those frames.
            for _ in range(5):
                self._picam.capture_array()
        elif self._cap is not None and self.source.isdigit():
            for _ in range(settle_frames):
                self._cap.read()
            # V4L2/UVC drivers keep the current auto-chosen values when auto mode is switched off.
            # Support is driver-dependent; check with `v4l2-ctl -d /dev/video0 --list-ctrls`.
            self._cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # V4L2: 1 = manual, 3 = auto

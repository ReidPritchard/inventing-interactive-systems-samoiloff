"""WS2812B LED strip backlight, driven by rpi_ws281x in SPI mode.

Wire the strip's data line to SPI0 MOSI (GPIO10, physical pin 19). rpi_ws281x picks its SPI
driver for GPIO10, which needs no root (only membership in the `spi` group). PWM on GPIO18 is
not used: it needs root, and GPIO18 is taken by the hifiberry-dac overlay.

The SPI clock is derived from the VPU core clock, which scales with load on a Pi 3 / Zero 2 W
and would shift the bit timing, so the core clock must be pinned in /boot/firmware/config.txt.
"""

import numpy as np

LED_DATA_PIN = 10  # BCM pin for the strip's data line: SPI0 MOSI


class LEDStrip:
    """WS2812B strip backlight.

    In nearly every case we will be setting the full strip to a single color, so this class is
    designed for that use case. Colors are BGR (0-255) to match the camera frames and color.py.
    """

    def __init__(self, num_leds: int, data_pin: int = LED_DATA_PIN):
        """Initialize a strip of `num_leds` LEDs on `data_pin` and turn it off."""
        # rpi_ws281x is pip-installed on the Pi only (see scripts/pi setup); import only when used.
        from rpi_ws281x import PixelStrip, ws

        self.num_leds = num_leds
        self._strip = PixelStrip(num_leds, data_pin, strip_type=ws.WS2811_STRIP_GRB)
        self._strip.begin()
        self.off()

    def set_brightness(self, brightness: float):
        """Set the brightness of the strip (0.0-1.0)."""
        self._strip.setBrightness(int(np.clip(brightness, 0.0, 1.0) * 255))
        self._strip.show()

    def set_color(self, color: tuple[int, int, int]):
        """Set the entire LED strip to a single BGR color (sRGB-encoded, as the camera sees it)."""
        self.led_color = self.calibrate_color(color)
        b, g, r = self.led_color
        for i in range(self.num_leds):
            self._strip.setPixelColorRGB(i, r, g, b)
        self._strip.show()

    def off(self):
        """Turn every LED off."""
        self.set_color((0, 0, 0))

    def close(self):
        """Turn the strip off and release the SPI device."""
        self.off()
        self._strip._cleanup()  # rpi_ws281x's only release call; it also runs from __del__

    @staticmethod
    def calibrate_color(color: tuple[int, int, int]) -> tuple[int, int, int]:
        """Convert a color to a linearized calibrated color for the LED strip.

        Camera and color.py values are gamma-encoded sRGB, but WS2812B duty cycle is linear in
        emitted light, so undo the sRGB transfer curve; otherwise mid-tones come out too bright.
        """
        c = np.clip(np.asarray(color, dtype=np.float64) / 255.0, 0.0, 1.0)
        linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        b, g, r = (int(v) for v in np.rint(linear * 255.0))
        return b, g, r

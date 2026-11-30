# iis-final

Python project for Raspberry Pi (Raspberry Pi OS Bookworm, Python 3.11+).

## Setup

With [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run iis-final
uv run pytest
```

## Developing on the Pi

Edit on the laptop and let `scripts/pi` copy the code over and run it on the Pi over SSH
(see [USB connection](#usb-connection-gadget-mode)):

```sh
scripts/pi setup               # once: apt-installs numpy, opencv, picamera2, pytest, debugpy; pip-installs rpi_ws281x
scripts/pi test                # sync + pytest on the Pi (extra args go to pytest)
scripts/pi run picam           # sync + run; the OpenCV window is forwarded over X11 (ssh -Y)
scripts/pi run picam --no-display
scripts/pi debug picam         # sync + wait for a debugger (see below)
scripts/pi shell               # ssh into ~/iis-final on the Pi
```

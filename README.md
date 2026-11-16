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

Every command except `setup` and `shell` syncs first, so the Pi always runs what is on
disk. Target: `PI_HOST` (default `langer@LangFobDev.local`), `PI_DIR` (default
`iis-final`), `DEBUG_PORT` (default `5678`).

On the Pi, dependencies come from apt, not pip, and the code runs from `src/` via
`PYTHONPATH` without being installed. `picamera2` is built against apt's numpy 1.x; pip's
numpy 2.x would break it. So the Pi runs apt's OpenCV 4.6, not the version pinned in
`pyproject.toml`; keep to APIs both support. The one exception is `rpi_ws281x` (LED strip),
which apt does not package; `setup` pip-installs it into the user's site-packages.

Debugging in VS Code (needs the Python Debugger extension):

- **Debug on Pi** runs `scripts/pi debug` as a pre-launch task and attaches once debugpy is
  listening. Breakpoints in `src/` map to the Pi's copy. debugpy listens only on the Pi's
  localhost; the SSH tunnel carries the connection.
- **Debug locally** runs the app on the laptop.
- Tasks **Pi: run**, **Pi: test**, **Pi: setup** are under *Run Task*.

Without VS Code: run `scripts/pi debug ...`, then attach any DAP client to `localhost:5678`.

## Usage

```sh
iis-final                    # webcam 0, live window; press q to quit
iis-final picam              # Pi camera module (needs: sudo apt install python3-picamera2)
iis-final photo.jpg          # still image or video file
iis-final 0 --no-display     # headless: log colors instead of showing a window
```

Shows the camera feed. With `--color`, each frame also gets the mean color of a center box, converted to CIE L*a*b*.

Code layout:

- `camera.py`: `frames(source)` yields BGR frames from any source.
- `color.py`: color measurement and conversion.
- `led.py`: `LEDStrip` drives the WS2812B backlight via `rpi_ws281x` in SPI mode (data on GPIO10).
- `main.py`: loop that ties them together and draws the overlay.

`--system-site-packages` lets the venv use Pi hardware libraries installed via apt
(e.g. `python3-picamera2`, `python3-lgpio`), which are not reliably pip-installable.

## USB connection (gadget mode)

The Pi (`langer@LangFobDev.local`) acts as a USB Ethernet device, so you can work on it over a single cable, with no WiFi needed.

- Plug a data micro-USB cable into the Pi's **USB** port (middle, not PWR). That one cable powers it too.
- `ssh langer@LangFobDev.local` (fallback: `ssh langer@10.42.0.109`). Use the same host for `rsync`/`scp` and VS Code Remote-SSH.
- The laptop shares its internet with the Pi over the cable, so `pip`/`apt` work.

Setup, for reference:

- Pi: `dtoverlay=dwc2,dr_mode=peripheral` in `/boot/firmware/config.txt`; `g_ether` loaded via `/etc/modules-load.d/usb-gadget.conf` with fixed MACs in `/etc/modprobe.d/g_ether.conf`; `/etc/udev/rules.d/90-usb-gadget-managed.rules` lets NetworkManager manage `usb0`; NetworkManager connection `usb-gadget` (DHCP, route metric 700 so WiFi is preferred when present).
- Laptop: NetworkManager connection `langfob-usb` with `ipv4.method shared`, matched to MAC `02:4c:46:00:00:02`. Another computer needs the same profile:
  `nmcli con add type ethernet con-name langfob-usb ethernet.mac-address 02:4c:46:00:00:02 ipv4.method shared`

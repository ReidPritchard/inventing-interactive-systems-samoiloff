# IIS Final Project

# Samoiloff Effect Drawing Pad

Reid Pritchard, Hannah Soria, Bobby Bourque

# Summary

The Samoiloff effect is a visual illusion where colors appear black in certain lights when they contain no frequencies to reflect into the observer's eye.

We created a lightbox-style drawing station with LEDs underneath a semi-transparent piece of acrylic that a user can draw on with Expo marker. There is a Raspberry Pi with a camera module pointed at the drawing surface which is calibrated to accurately sample the colors drawn. From there, the LEDs can be set to a color to either blend it into the background or have it stand out.

We originally wanted to make it so that any color drawn will be as closely isolated as possible; however, we were limited by RGB LEDs. The most effective way to isolate a color was to use full blast of one channel of the LED, and adding any other channel to give nuance to the color also gave the pigment more opportunity to reflect that light.

# Instructions

1. Plug in the Raspberry Pi and place in camera slot.
2. Draw on the drawing surface.
3. See "Running the Program" below.
4. Have fun :)

# Demo Video

[LINK](https://youtu.be/tplAWT7cA6s)

# Progress Photos

![laser cut box assembled with painter's tape](progress-photos/pre-paint.png)

![lasercutting the box](progress-photos/lasercut.png)

![attaching the camera module](progress-photos/camera.png)

![testing the lights with different colors](progress-photos/light-test.png)

![playing with the lightbox and doing a test drawing](progress-photos/test-draw.png)

# Running the Program

Python project for Raspberry Pi (Raspberry Pi OS Bookworm, Python 3.11+).

## Setup

With [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run iis-final            # this will run on a Pi, but fail on a laptop because of missing LEDs
uv run iis-final --no-leds  # but this will run on a laptop! Kinda neat but not super useful without the rig
uv run iis-final --help     # see all the options for the program

```

## Developing on the Pi

Edit on the laptop and let `scripts/pi` copy the code over and run it on the Pi over SSH

```sh
scripts/pi setup               # once: apt-installs numpy, opencv, picamera2, pytest, debugpy; pip-installs rpi_ws281x
scripts/pi run picam           # sync + run; the OpenCV window is forwarded over X11 (ssh -Y)
scripts/pi run picam --help    # see all the options for the program
scripts/pi shell               # ssh into ~/iis-final on the Pi
```

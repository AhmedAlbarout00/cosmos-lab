# COSMOS LAB — Computational Physics & Astronomy Explorer

An interactive orbital-mechanics lab written in Python. Pick a body, change its mass, distance and launch speed, and watch it orbit a star, a planet or a black hole while the program computes its energy, period and orbit shape in real time. Switch on Einstein's correction and watch the orbit slowly turn.

![COSMOS LAB screenshot](screenshots/cosmos-lab.png)

**Full explanation for beginners** (physics, math, code and relativity): [docs/EXPLAINED.md](docs/EXPLAINED.md)

## What it does

- **Simulates** 13 bodies (planets, Halley's Comet, the Moon, the ISS, the star S2 around Sagittarius A*, and Alpha Centauri B) using Newton's law of gravity.
- **Computes** kinetic, potential and total energy, the orbit type (circle, ellipse, parabola, hyperbola), the period, and the closest and farthest distances.
- **Compares** three numerical methods (Euler, Velocity Verlet, Runge-Kutta 4) and shows how their energy errors differ.
- **Tests Kepler's laws**: shows the shaded areas of equal time (second law), and fits T² ∝ a³ to the simulated periods (third law).
- **Adds general relativity**: the Schwarzschild correction to the orbit, which makes the closest point turn (precession). A **Test Einstein** experiment compares the simulation with Einstein's formula, and a boost slider exaggerates the effect so that you can see it.
- **Shows time dilation**: how much slower a clock runs on the orbiting body.
- **Exports** the recorded data to a CSV file.

## Download

```bash
git clone https://github.com/AhmedAlbarout00/cosmos-lab.git
cd cosmos-lab
```

## How to run

You need Python 3.8 or newer.

```bash
pip install matplotlib        # also installs numpy
python cosmos_lab.py
```

Beginners can also use [Thonny](https://thonny.org): open `cosmos_lab.py`, install `matplotlib` from `Tools → Manage packages`, and press F5.

## Exercise

Near the top of the file, a line for Pluto is commented out. Copy it below the Neptune line, remove the `#`, and press **Test Kepler's law**. The slope stays at 1.5.

## Method

Each body is simulated with small time steps. The default method, Velocity Verlet, keeps the total energy almost constant over many orbits. The simulated periods agree with NASA's observed values to within about 1.3 % (Neptune is the largest difference).

## Data sources

- [NASA Planetary Fact Sheet](https://nssdc.gsfc.nasa.gov/planetary/factsheet/index.html)
- [Wikipedia: S2 (star)](https://en.wikipedia.org/wiki/S2_%28star%29)
- [Wikipedia: Alpha Centauri](https://en.wikipedia.org/wiki/Alpha_Centauri)

## Einstein's correction

With relativity on, Newton's pull is multiplied by `1 + 3h² / (c²r²)`, where `h` is the angular momentum per unit mass, `c` the speed of light and `r` the distance. This reproduces the orbit shape of a small body in the Schwarzschild solution of general relativity. The orbit then turns by about `6πGM / (c²a(1−e²))` radians every revolution.

| Orbit | Simulation | Einstein's formula |
|---|---|---|
| Mercury (arcsec per century) | 42.97 | 42.97 |
| Venus (arcsec per century) | 8.62 | 8.62 |
| Earth (arcsec per century) | 3.84 | 3.84 |
| Star S2 (arcmin per orbit) | 12.18 | 12.16 |

Astronomers measured this turn for the star S2 and found it consistent with general relativity ([GRAVITY Collaboration, 2020](https://arxiv.org/abs/2004.07187)).

![Einstein test](screenshots/einstein-test.png)

## Limits

This is not the whole of general relativity. It includes the main orbit correction around a non-rotating mass and a weak-field estimate of time dilation. It does not include rotating black holes, gravitational waves, or the bending of light. For two bodies of similar mass it is an approximation. The relativity boost slider is an exaggeration for teaching, not real physics. The program was tested with a non-interactive plotting backend; if a window fails on your computer, please report the error message.

# COSMOS LAB — Computational Physics & Astronomy Explorer

An interactive orbital-mechanics lab written in Python. Pick a body, change its mass, distance and launch speed, and watch it orbit a star, a planet or a black hole while the program computes its energy, period and orbit shape in real time.

![COSMOS LAB screenshot](screenshots/cosmos-lab.png)

## What it does

- **Simulates** 13 bodies (planets, Halley's Comet, the Moon, the ISS, the star S2 around Sagittarius A*, and Alpha Centauri B) using Newton's law of gravity.
- **Computes** kinetic, potential and total energy, the orbit type (circle, ellipse, parabola, hyperbola), the period, and the closest and farthest distances.
- **Compares** three numerical methods (Euler, Velocity Verlet, Runge-Kutta 4) and shows how their energy errors differ.
- **Tests Kepler's laws**: shows the shaded areas of equal time (second law), and fits T² ∝ a³ to the simulated periods (third law).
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

## Limits

This is a Newtonian model. Near a black hole, Einstein's general relativity adds effects that it does not include. The program was tested with a non-interactive plotting backend; if a window fails on your computer, please report the error message.

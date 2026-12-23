"""
COSMOS LAB - Computational Physics & Astronomy Explorer
An interactive orbital-mechanics laboratory written in Python.
Version 1.1: Newton's gravity, plus the main correction from Einstein's general relativity.

How to run (Python 3.8 or newer, matplotlib 3.7 or newer):
    pip install matplotlib        (this also installs numpy)
    python cosmos_lab.py

Sections of this file:
    1. Constants and data
    2. Physics and numerical integration
    3. The simulation (state and time stepping)
    4. The window: controls, drawing, results and experiments
"""
import csv
import math
import textwrap
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from matplotlib.widgets import Button, RadioButtons, Slider

# =====================================================================
# 1. CONSTANTS AND DATA
# =====================================================================
G = 6.6743e-11            # gravitational constant, m^3 / (kg s^2)
C = 299_792_458.0         # speed of light, m/s
AU = 1.495978707e11       # astronomical unit (mean Earth-Sun distance), m
DAY = 86400.0             # seconds in a day
YEAR = 365.25 * DAY
MSUN = 1.9885e30          # mass of the Sun, kg
MEARTH = 5.972e24         # mass of the Earth, kg
RSUN = 6.957e8            # radius of the Sun, m


@dataclass
class Center:
    name: str
    mass: float           # kg
    radius: float         # m
    color: str


@dataclass
class Body:
    name: str
    center: Center
    mass: float           # kg
    radius: float         # m
    a: float              # semi-major axis, m
    e: float              # eccentricity (0 = circle)
    period: float         # observed orbital period, s
    color: str
    note: str
    comet: bool = False


SUN = Center("Sun", MSUN, RSUN, "#ffc857")
EARTH = Center("Earth", MEARTH, 6.371e6, "#4c9be8")
SGR_A = Center("Sagittarius A*", 4.26e6 * MSUN, 1.26e10, "#000000")
ALPHA_CEN_A = Center("Alpha Centauri A", 1.0788 * MSUN, 1.22 * RSUN, "#ffe29a")

# Planet data: NASA Planetary Fact Sheet. Star S2 and Alpha Centauri: Wikipedia.
# YOUR FIRST EXERCISE - add Pluto: paste this line below Neptune (remove the #),
# run the program and click "Test Kepler's law". Pluto should fall on the line.
#   Body("Pluto", SUN, 1.30e22, 1.188e6, 5906.4e9, 0.244, 90560 * DAY, "#c9b8a6", "A dwarf planet."),
BODIES = [
    Body("Mercury", SUN, 3.30e23, 2.44e6, 57.909e9, 0.2056, 88.0 * DAY, "#b9aea0",
         "Closest planet to the Sun, with the most elongated planetary orbit."),
    Body("Venus", SUN, 4.87e24, 6.052e6, 108.21e9, 0.0068, 224.7 * DAY, "#e8cda2",
         "Its orbit is very close to a circle."),
    Body("Earth", SUN, 5.97e24, 6.371e6, 149.598e9, 0.0167, 365.2 * DAY, "#4c9be8",
         "Our planet. Change the speed and watch the orbit reshape."),
    Body("Mars", SUN, 6.42e23, 3.39e6, 227.956e9, 0.0935, 687.0 * DAY, "#e2714b",
         "Its orbit led Kepler to discover that orbits are ellipses."),
    Body("Jupiter", SUN, 1.898e27, 6.99e7, 778.479e9, 0.0487, 4331 * DAY, "#d9a066",
         "Raise its mass x1000 and watch the Sun move!"),
    Body("Saturn", SUN, 5.68e26, 5.82e7, 1432.041e9, 0.052, 10747 * DAY, "#ead9a6",
         "One trip around the Sun takes about 29 years."),
    Body("Uranus", SUN, 8.68e25, 2.54e7, 2867.043e9, 0.047, 30589 * DAY, "#8fe0e0",
         "Its orbit takes about 84 years."),
    Body("Neptune", SUN, 1.02e26, 2.46e7, 4514.953e9, 0.010, 59800 * DAY, "#6f8cff",
         "Predicted by mathematics before it was seen."),
    Body("Halley's Comet", SUN, 2.2e14, 5.5e3, 17.834 * AU, 0.967, 75.3 * YEAR, "#cfefff",
         "A very stretched orbit: it speeds up near the Sun.", comet=True),
    Body("Moon", EARTH, 7.34e22, 1.737e6, 3.844e8, 0.055, 27.3 * DAY, "#d5d9e0",
         "Orbits the Earth."),
    Body("Space Station", EARTH, 4.2e5, 50.0, 6.791e6, 0.0005, 92.9 * 60, "#ffffff",
         "About 420 km up. Slow it by 4% and see."),
    Body("Star S2", SGR_A, 14 * MSUN, 5 * RSUN, 1031 * AU, 0.8847, 16.05 * YEAR, "#9fd0ff",
         "Orbits the black hole at the center of our galaxy."),
    Body("Alpha Centauri B", ALPHA_CEN_A, 0.9092 * MSUN, 0.86 * RSUN, 23.299 * AU, 0.5195,
         79.762 * YEAR, "#ffb877", "Both stars circle their shared center of mass."),
]

# =====================================================================
# 2. PHYSICS AND NUMERICAL INTEGRATION
# Two-body problem: we follow the position (x, y) of the orbiting body
# relative to the central one:      r'' = -G (M + m) r / |r|^3
# A "state" is the tuple (x, y, vx, vy).   mu = G (M + m)
#
# General relativity (Schwarzschild orbit) multiplies Newton's pull by
#       1 + 3 h^2 / (c^2 r^2)        h = angular momentum per unit mass
# h stays constant along an orbit, so we store  k = 3 h^2 / c^2  once.
# k = 0 gives pure Newtonian gravity.
# =====================================================================
def acceleration(x, y, mu, k=0.0):
    """Gravitational acceleration, pointing toward the central body."""
    r = math.hypot(x, y)
    # The vector r has length r, so r / r**3 has length 1 / r**2: the pull falls off with the square of the distance.
    pull = -mu / r ** 3 * (1 + k / r ** 2)
    return pull * x, pull * y


def relativity_constant(state, boost=1.0):
    """k = 3 h^2 / c^2 for this orbit (boost > 1 exaggerates the effect)."""
    x, y, vx, vy = state
    return 3 * boost * (x * vy - y * vx) ** 2 / C ** 2


def precession_formula(mu, a, e, boost=1.0):
    """Einstein's formula: how far the closest point turns in one orbit (radians)."""
    return 6 * math.pi * mu * boost / (C ** 2 * a * (1 - e * e))


def euler_step(x, y, vx, vy, dt, mu, k=0.0):
    """Euler's method: the simplest and least accurate."""
    ax, ay = acceleration(x, y, mu, k)
    return x + vx * dt, y + vy * dt, vx + ax * dt, vy + ay * dt


def verlet_step(x, y, vx, vy, dt, mu, k=0.0):
    """Velocity Verlet: conserves energy well."""
    ax, ay = acceleration(x, y, mu, k)
    x += vx * dt + 0.5 * ax * dt * dt
    y += vy * dt + 0.5 * ay * dt * dt
    bx, by = acceleration(x, y, mu, k)
    return x, y, vx + 0.5 * (ax + bx) * dt, vy + 0.5 * (ay + by) * dt


def rk4_step(x, y, vx, vy, dt, mu, k=0.0):
    """Fourth-order Runge-Kutta: very accurate."""
    def derivative(s):
        return (s[2], s[3], *acceleration(s[0], s[1], mu, k))

    s = (x, y, vx, vy)
    k1 = derivative(s)
    k2 = derivative([s[i] + 0.5 * dt * k1[i] for i in range(4)])
    k3 = derivative([s[i] + 0.5 * dt * k2[i] for i in range(4)])
    k4 = derivative([s[i] + dt * k3[i] for i in range(4)])
    return tuple(s[i] + dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(4))


METHODS = {"Velocity Verlet": verlet_step, "Runge-Kutta 4": rk4_step, "Euler": euler_step}


def advance(state, dt, mu, method, r_min, eta, k=0.0):
    """Move forward by dt, with smaller sub-steps close to the center.
    eta = 2*pi / (steps per orbit). Returns (new_state, collided)."""
    step = METHODS[method]
    left = dt
    while left > 0:
        r = math.hypot(state[0], state[1])
        h = min(left, 1.2 * eta * math.sqrt(r ** 3 / (mu * (1 + k / r ** 2)))) if mu > 0 else left
        state = step(*state, h, mu, k)
        left -= h
        if math.hypot(state[0], state[1]) <= r_min:
            return state, True
    return state, False


@dataclass
class Orbit:
    kind: str             # Circle, Ellipse, Parabola or Hyperbola
    bound: bool           # True if the body cannot escape
    e: float              # eccentricity
    a: float              # semi-major axis, m
    p: float              # semi-latus rectum, m
    h: float              # angular momentum per unit mass
    omega: float          # direction of the closest point, rad
    period: float         # Kepler's third law, s
    closest: float        # m
    farthest: float       # m


def orbital_elements(state, mu):
    """Kepler's analytic solution from a position and a velocity."""
    x, y, vx, vy = state
    r = math.hypot(x, y)
    v2 = vx * vx + vy * vy
    specific_energy = v2 / 2 - mu / r
    h = x * vy - y * vx
    rv = x * vx + y * vy
    ex = ((v2 - mu / r) * x - rv * vx) / mu       # eccentricity vector
    ey = ((v2 - mu / r) * y - rv * vy) / mu
    e = math.hypot(ex, ey)
    p = h * h / mu
    parabola = abs(specific_energy) < 0.001 * mu / r      # total energy (almost) zero
    bound = specific_energy < 0 and not parabola
    a = -mu / (2 * specific_energy) if bound else math.inf
    if parabola:
        kind = "Parabola"
    elif not bound:
        kind = "Hyperbola"
    else:
        kind = "Circle" if e < 0.005 else "Ellipse"
    return Orbit(kind, bound, e, a, p, h,
                 omega=math.atan2(ey, ex) if e > 1e-6 else 0.0,
                 period=2 * math.pi * math.sqrt(a ** 3 / mu) if bound else math.inf,
                 closest=p / (1 + e),
                 farthest=a * (1 + e) if bound else math.inf)


def theory_orbit(orbit, r_max):
    """Points of the exact orbit, for the dashed line."""
    if orbit.bound:
        angle = np.linspace(0, 2 * np.pi, 721)
        x = orbit.a * (np.cos(angle) - orbit.e)
        y = orbit.a * math.sqrt(1 - orbit.e ** 2) * np.sin(angle)
    else:
        limit = math.acos(max(-1.0, min(1.0, (orbit.p / r_max - 1) / orbit.e)))
        nu = np.linspace(-limit, limit, 721)
        r = orbit.p / (1 + orbit.e * np.cos(nu))
        x, y = r * np.cos(nu), r * np.sin(nu)
    c, s = math.cos(orbit.omega), math.sin(orbit.omega)
    return x * c - y * s, x * s + y * c


def measure_period(M, m, a, e):
    """Time one full orbit by simulation only (without Kepler's formula)."""
    mu = G * (M + m)
    r = a * (1 - e)
    state = (r, 0.0, 0.0, math.sqrt(mu * (1 + e) / r))
    t = angle = 0.0
    while True:
        dt = 0.005 * math.sqrt(math.hypot(state[0], state[1]) ** 3 / mu)
        x, y = state[0], state[1]
        state = rk4_step(*state, dt, mu)
        turn = math.atan2(x * state[1] - y * state[0], x * state[0] + y * state[1])
        if angle + turn >= 2 * math.pi:
            return t + dt * (2 * math.pi - angle) / turn
        angle += turn
        t += dt


def measure_precession(M, m, a, e, relativity=True, orbits=4):
    """Measure by simulation how far the closest point turns in one orbit (radians)."""
    mu = G * (M + m)
    r = a * (1 - e)
    state = (r, 0.0, 0.0, math.sqrt(mu * (1 + e) / r))       # start at the closest point
    k = relativity_constant(state) if relativity else 0.0
    angle, turned, found = 0.0, 0.0, 0
    while found < orbits:
        dt = 0.005 * math.sqrt(math.hypot(state[0], state[1]) ** 3 / mu)
        old = state
        state = rk4_step(*old, dt, mu, k)
        before = old[0] * old[2] + old[1] * old[3]            # negative: coming closer
        after = state[0] * state[2] + state[1] * state[3]     # positive: moving away
        if before < 0 <= after:
            exact = rk4_step(*old, dt * before / (before - after), mu, k)
            new_angle = math.atan2(exact[1], exact[0])
            turned += (new_angle - angle + math.pi) % (2 * math.pi) - math.pi
            angle = new_angle
            found += 1
    return turned / orbits


def compare_methods(state0, mu, r_min, orbits=10, steps=500):
    """Largest relative energy error (%) of each method as time passes."""
    r0 = math.hypot(state0[0], state0[1])
    orbit = orbital_elements(state0, mu)
    period = orbit.period if orbit.bound else 2 * math.pi * math.sqrt(r0 ** 3 / mu)

    def energy(s):
        return (s[2] ** 2 + s[3] ** 2) / 2 - mu / math.hypot(s[0], s[1])

    E0 = energy(state0)
    reference = max(abs(E0), 0.05 * mu / r0)
    results = {}
    for method in METHODS:
        state, times, errors, worst = state0, [], [], 0.0
        for i in range(1, orbits * steps + 1):
            state, collided = advance(state, period / steps, mu, method, r_min, 2 * math.pi / steps)
            if collided:
                break
            worst = max(worst, abs((energy(state) - E0) / reference))
            if i % (steps // 50) == 0:
                times.append(i / steps)
                errors.append(100 * max(worst, 1e-16))
                worst = 0.0
        results[method] = (times, errors)
    return results

# =====================================================================
# 3. THE SIMULATION: current settings, state and time stepping
# =====================================================================
class Simulation:
    def __init__(self):
        self.method = "Velocity Verlet"
        self.steps = 2000                 # time steps per orbit
        self.relativity = False           # Einstein's correction on or off
        self.boost = 1.0                  # 1 = the real effect
        self.choose(BODIES[2])            # start with the Earth

    def choose(self, body):
        """Select a body and load its real values."""
        self.body = body
        self.mass_factor = self.central_factor = self.distance_factor = 1.0
        self.angle = 90.0                 # 90 degrees = sideways to the center
        mu = G * (body.center.mass + body.mass)
        r = body.a * (1 - body.e)         # we start at the closest point
        self.v0 = self.v0_real = math.sqrt(mu * (1 + body.e) / r)   # vis-viva equation
        self.reset()

    # Numbers that follow from the settings
    @property
    def M(self):
        return self.body.center.mass * self.central_factor

    @property
    def m(self):
        return self.body.mass * self.mass_factor

    @property
    def mu(self):
        return G * (self.M + self.m)

    @property
    def r0(self):
        return self.body.a * (1 - self.body.e) * self.distance_factor

    @property
    def circular_speed(self):
        return math.sqrt(self.mu / self.r0)

    def reset(self):
        rad = math.radians(self.angle)
        self.state = (self.r0, 0.0, self.v0 * math.cos(rad), self.v0 * math.sin(rad))
        self.state0 = self.state
        self.t = 0.0
        self.gravity = True
        self.crashed = False
        self.restarted = False
        self.start_orbit()

    def start_orbit(self):
        """Begin a new orbit from the current position and velocity."""
        self.orbit = orbital_elements(self.state, self.mu)
        self.r_min = self.body.center.radius + self.body.radius    # collision distance
        self.k = 0.0                                               # Newton only
        if self.relativity:
            self.k = relativity_constant(self.state, self.boost)
            # nothing comes back from inside the event horizon
            self.r_min = max(self.r_min, 2 * self.mu * self.boost / C ** 2)
        x, y, vx, vy = self.state
        at_closest = (abs(x * vx + y * vy) < 1e-9 * math.hypot(x, y) * math.hypot(vx, vy)
                      and math.hypot(vx, vy) ** 2 > 1.01 * self.mu / math.hypot(x, y))
        self.closest_angle = math.atan2(y, x) if at_closest else None
        self.measured_precession = None
        T0 = 2 * math.pi * math.sqrt(self.r0 ** 3 / self.mu)
        reference = min(self.orbit.period, 200 * T0) if self.orbit.bound else T0
        self.reference_period = reference
        self.dt = reference / self.steps
        self.rate = reference / 10 if self.orbit.bound else T0 / 4   # sim seconds per real second
        K, U, E = self.energies()
        self.E0 = E
        r = math.hypot(self.state[0], self.state[1])
        self.E_scale = max(abs(E), 0.05 * G * self.M * self.m / r)
        self.trail = deque([self.state[:2]], maxlen=5000 if self.relativity else 1600)
        self.history = deque(maxlen=720)          # (t, K, U, E, speed, distance)
        self.sectors = deque(maxlen=11)           # finished Kepler sectors
        self.sector_points = [self.state[:2]]
        self.sector_area = 0.0
        self.sector_start = self.t
        self.sector_number = 0
        self.swept = 0.0
        self.revolution_start = self.t
        self.measured_period = None
        self.accumulator = 0.0
        self.record()

    def energies(self):
        """Kinetic, potential and total mechanical energy (joules)."""
        x, y, vx, vy = self.state
        reduced_mass = self.M * self.m / (self.M + self.m)
        K = 0.5 * reduced_mass * (vx * vx + vy * vy)
        r = math.hypot(x, y)
        U = -G * self.M * self.m / r * (1 + self.k / (3 * r * r)) if self.gravity else 0.0
        return K, U, K + U

    def record(self):
        x, y, vx, vy = self.state
        self.history.append((self.t, *self.energies(), math.hypot(vx, vy), math.hypot(x, y)))
        self.recorded_t, self.recorded_angle = self.t, 0.0

    def add_point(self, points, x, y):
        """Keep a point only if it moved far enough to be visible."""
        last = points[-1]
        if math.hypot(x - last[0], y - last[1]) > max(0.012 * math.hypot(x, y), 0.004 * self.r0):
            points.append((x, y))

    def step(self):
        px, py, pvx, pvy = self.state
        self.state, self.crashed = advance(self.state, self.dt, self.mu if self.gravity else 0.0,
                                           self.method, self.r_min, 2 * math.pi / self.steps, self.k)
        self.t += self.dt
        x, y = self.state[0], self.state[1]

        # Measure the period: add up the angle until it reaches 360 degrees
        turn = math.atan2(px * y - py * x, px * x + py * y)
        before = abs(self.swept)
        self.swept += turn
        self.recorded_angle += abs(turn)
        if self.gravity and abs(self.swept) >= 2 * math.pi:
            crossing = self.t - self.dt + self.dt * (2 * math.pi - before) / abs(turn)
            self.measured_period = crossing - self.revolution_start
            self.revolution_start = crossing
            self.swept -= math.copysign(2 * math.pi, self.swept)

        # Precession: find the closest point of each orbit and see how far it turned
        before = px * pvx + py * pvy
        after = x * self.state[2] + y * self.state[3]
        if self.gravity and before < 0 <= after:
            f = before / (before - after)
            angle = math.atan2(py + (y - py) * f, px + (x - px) * f)
            if self.closest_angle is not None:
                self.measured_precession = (angle - self.closest_angle + math.pi) % (2 * math.pi) - math.pi
            self.closest_angle = angle

        self.add_point(self.trail, x, y)

        # Kepler's second law: every sector lasts T/12
        if self.gravity and self.orbit.bound:
            length = self.orbit.period / 12
            if self.t - self.sector_start >= length:
                f = (self.sector_start + length - (self.t - self.dt)) / self.dt
                bx, by = px + (x - px) * f, py + (y - py) * f
                self.sector_area += 0.5 * abs(px * by - py * bx)
                self.sector_points.append((bx, by))
                self.sectors.append((self.sector_number, self.sector_area, self.sector_points))
                self.sector_number += 1
                self.sector_start += length
                self.sector_area = 0.5 * abs(bx * y - by * x)
                self.sector_points = [(bx, by), (x, y)]
            else:
                self.sector_area += 0.5 * abs(px * y - py * x)
                self.add_point(self.sector_points, x, y)

        if (self.t - self.recorded_t >= self.reference_period / 240
                or self.recorded_angle > 0.06 or self.crashed):
            self.record()

    def run(self, seconds):
        """Advance the simulation by this much simulated time."""
        self.accumulator += seconds
        count = 0
        while self.accumulator >= self.dt and not self.crashed and count < 3000:
            self.step()
            self.accumulator -= self.dt
            count += 1
        if count == 3000:
            self.accumulator = 0.0

# =====================================================================
# 4. THE WINDOW: controls, drawing, results and experiments
# =====================================================================
BG, PANEL, BUTTON, HOVER = "#0a0f1e", "#111a2d", "#19243c", "#2c3b5e"
INK, MUTED, ACCENT = "#e9eefb", "#99a8c9", "#ffc857"
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
VELOCITY_COLOR, GRAVITY_COLOR = "#35d6b5", "#ff6b81"
SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(x, digits=3):
    """Format a number, using 1.23×10⁴⁵ for very large or small values."""
    if not math.isfinite(x):
        return "∞"
    if x == 0:
        return "0"
    exponent = math.floor(math.log10(abs(x)))
    if -3 <= exponent < 6:
        return f"{x:,.{max(0, digits - 1 - exponent)}f}"
    mantissa = x / 10 ** exponent
    if abs(round(mantissa, digits - 1)) >= 10:
        mantissa, exponent = mantissa / 10, exponent + 1
    return f"{mantissa:.{digits - 1}f}×10{str(exponent).translate(SUPERSCRIPTS)}"


def time_unit(seconds):
    if seconds < 3 * 3600:
        return 60.0, "min"
    if seconds < 3 * DAY:
        return 3600.0, "hours"
    if seconds < 3 * YEAR:
        return DAY, "days"
    return YEAR, "years"


def format_time(seconds):
    unit, name = time_unit(seconds)
    return f"{sci(seconds / unit, 4)} {name}"


def format_distance(meters):
    return f"{sci(meters / AU, 4)} AU" if meters >= 0.05 * AU else f"{meters / 1000:,.0f} km"


def format_angle(radians):
    degrees = math.degrees(radians)
    if abs(degrees) >= 1:
        return f"{degrees:.2f}°"
    if abs(degrees) >= 1 / 60:
        return f"{degrees * 60:.2f} arcmin"
    return f"{sci(degrees * 3600)} arcsec"


def format_lag(seconds_per_day):
    if seconds_per_day >= 1:
        return f"{sci(seconds_per_day)} s/day"
    if seconds_per_day >= 1e-3:
        return f"{sci(seconds_per_day * 1e3)} ms/day"
    return f"{sci(seconds_per_day * 1e6)} µs/day"


class App:
    def __init__(self):
        plt.rcParams.update({
            "font.size": 8.5, "text.color": INK, "axes.facecolor": PANEL, "axes.edgecolor": "#273452",
            "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
            "grid.color": "#22304e", "legend.frameon": False,
            "figure.facecolor": BG, "savefig.facecolor": BG,
        })
        self.sim = Simulation()
        self.running = True
        self.show_vectors = True
        self.show_areas = False
        self.playback = 1.0
        self.layers = None          # saved background pictures, for fast redrawing
        self.need_redraw = False
        self.fig = plt.figure(figsize=(13, 7.3))
        self.fig.canvas.manager.set_window_title("COSMOS LAB")
        self.scale = 1.0
        self.build_plots()
        self.build_controls()
        self.after_change()
        # remember the designed text sizes, then keep them in proportion to the window
        self.text_sizes = {text: text.get_fontsize() for text in self.fig.findobj(Text)}
        self.fig.canvas.mpl_connect("resize_event", self.on_resize)
        self.on_resize()
        self.fig.canvas.mpl_connect("draw_event", self.on_draw)
        self.fig.canvas.mpl_connect("close_event", self.on_close)
        self.last_time = self.last_panels = time.perf_counter()
        self.timer = self.fig.canvas.new_timer(interval=30)     # about 30 frames per second
        self.timer.add_callback(self.tick)
        self.timer.start()

    # ---------- layout ----------
    def build_plots(self):
        fig = self.fig
        fig.text(0.008, 0.978, "COSMOS LAB", fontsize=16, fontweight="bold", va="top")
        fig.text(0.185, 0.978, "Computational Physics & Astronomy Explorer", fontsize=11,
                 color=MUTED, va="top")

        ax = self.ax = fig.add_axes([0.19, 0.35, 0.355, 0.585], facecolor="#060a15")
        ax.set_aspect("equal", adjustable="box", anchor="E")     # same scale on x and y
        self.theory_line, = ax.plot([], [], "--", color=MUTED, lw=1, alpha=0.7)
        self.theory_line_center, = ax.plot([], [], "--", color=MUTED, lw=1, alpha=0.7)

        # Everything that moves is "animated": it is redrawn quickly on its own
        self.trail_line, = ax.plot([], [], lw=2, animated=True)
        self.trail_line_center, = ax.plot([], [], lw=2, color=ACCENT, animated=True)
        self.tail_line, = ax.plot([], [], lw=5, color="#beebff", alpha=0.6, animated=True)
        self.center_disk = ax.add_patch(Circle((0, 0), 1, animated=True, zorder=3))
        self.barycenter, = ax.plot([0], [0], "+", color="white", ms=11, animated=True, zorder=5)
        self.body_dot, = ax.plot([], [], "o", animated=True, zorder=4)
        arrow = dict(arrowstyle="-|>", lw=2, shrinkA=0, shrinkB=0)
        self.velocity_arrow = ax.annotate("", (0, 0), (0, 0), annotation_clip=False,
                                          arrowprops={**arrow, "color": VELOCITY_COLOR})
        self.force_arrow = ax.annotate("", (0, 0), (0, 0), annotation_clip=False,
                                       arrowprops={**arrow, "color": GRAVITY_COLOR})
        for vector in (self.velocity_arrow, self.force_arrow):
            vector.arrow_patch.set_clip_path(ax.patch)      # cut at the edge of the plot
        self.velocity_label = ax.text(0, 0, "v", color=VELOCITY_COLOR, fontweight="bold",
                                      ha="center", va="center", clip_on=True)
        self.force_label = ax.text(0, 0, "F", color=GRAVITY_COLOR, fontweight="bold",
                                   ha="center", va="center", clip_on=True)
        self.name_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontweight="bold")
        self.time_text = ax.text(0.98, 0.98, "", transform=ax.transAxes, va="top", ha="right")
        self.status_text = ax.text(0.5, 0.02, "", transform=ax.transAxes, ha="center",
                                   color=GRAVITY_COLOR, fontweight="bold")
        self.sector_patches = [ax.add_patch(Polygon([(0, 0), (0, 0)], color=ACCENT, lw=0, visible=False))
                               for _ in range(12)]
        self.moving = self.sector_patches + [self.trail_line, self.trail_line_center, self.tail_line, self.center_disk,
                       self.barycenter, self.body_dot, self.velocity_arrow, self.force_arrow,
                       self.velocity_label, self.force_label, self.name_text, self.time_text,
                       self.status_text]
        for artist in self.moving:
            artist.set_animated(True)

        self.results_text = fig.text(0.562, 0.94, "", va="top", family="monospace", fontsize=8, linespacing=1.32)
        self.explain_text = fig.text(0.562, 0.505, "", va="top", fontsize=8.5, linespacing=1.35)

        self.ax_energy = fig.add_axes([0.795, 0.69, 0.19, 0.22])
        self.ax_speed = fig.add_axes([0.795, 0.385, 0.19, 0.225])
        self.ax_distance = fig.add_axes([0.795, 0.075, 0.19, 0.225])
        self.energy_lines = [self.ax_energy.plot([], [], color=color, lw=1.8, label=label)[0]
                             for color, label in ((BLUE, "K kinetic"), (ORANGE, "U potential"),
                                                  (AQUA, "E total"))]
        self.ax_energy.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=7,
                              handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
        self.speed_line, = self.ax_speed.plot([], [], color=BLUE, lw=1.8)
        self.distance_line, = self.ax_distance.plot([], [], color=ORANGE, lw=1.8)
        for chart in (self.ax_energy, self.ax_speed, self.ax_distance):
            chart.grid(True)
        # the numbers and the chart lines change often, so they are "animated" too
        for artist in (*self.energy_lines, self.speed_line, self.distance_line,
                       self.results_text, self.explain_text):
            artist.set_animated(True)

    # ---------- controls ----------
    def build_controls(self):
        self.radios = []
        self.add_radio([0.008, 0.535, 0.14, 0.365], "Orbiting body",
                       [body.name for body in BODIES], 2, self.on_body)
        self.add_radio([0.008, 0.428, 0.14, 0.078], "Method", list(METHODS), 0, self.on_method)

        actions = [("pause", self.on_pause), ("restart", self.on_restart), ("real", self.on_real),
                   ("gravity", self.on_gravity), ("relativity", self.on_relativity),
                   ("circular", self.on_circular),
                   ("escape", self.on_escape), ("vectors", self.on_vectors), ("areas", self.on_areas),
                   ("kepler", self.test_kepler), ("einstein", self.test_einstein),
                   ("compare", self.compare), ("csv", self.save_csv)]
        self.buttons = {}
        for i, (key, action) in enumerate(actions):
            button = Button(self.fig.add_axes([0.008, 0.388 - 0.0292 * i, 0.14, 0.026]),
                            self.button_labels()[key], color=BUTTON, hovercolor=HOVER)
            button.label.set_fontsize(8.5)
            button.on_clicked(action)
            self.buttons[key] = button           # keep a reference, or the button stops working

        rows = [("mass", "Body mass", -3, 6, self.on_mass),
                ("central", "Central mass", -1, 1, self.on_central),
                ("speed", "Initial speed", 0.1, 1.8, self.on_speed),
                ("distance", "Distance", -2, 2, self.on_distance),
                ("angle", "Launch angle", 30, 150, self.on_angle),
                ("steps", "Steps per orbit", 2, 4.3, self.on_steps),
                ("playback", "Playback speed", -2, 2, self.on_playback),
                ("boost", "Relativity boost", 0, 6, self.on_boost)]
        self.sliders = {}
        for i, (key, label, low, high, action) in enumerate(rows):
            slider = Slider(self.fig.add_axes([0.255, 0.255 - 0.035 * i, 0.235, 0.022]), label,
                            low, high, valinit=low, color=ACCENT, track_color=BUTTON, initcolor="none")
            slider.label.set_position((-0.035, 0.5))     # keep the text clear of the handle
            slider.on_changed(action)
            self.sliders[key] = slider

    def add_radio(self, box, title, labels, active, action):
        ax = self.fig.add_axes(box, facecolor=BG)
        ax.set_title(title, fontsize=9, fontweight="bold", loc="left")
        radio = RadioButtons(ax, labels, active=active, activecolor=ACCENT,
                             label_props={"color": [INK], "fontsize": [8]},
                             radio_props={"s": 28, "edgecolor": MUTED})
        radio.on_clicked(action)
        self.radios.append(radio)

    def button_labels(self):
        return {"pause": "Pause" if self.running else "Play",
                "restart": "Restart",
                "real": "Real values",
                "gravity": "Turn gravity off" if self.sim.gravity else "Turn gravity on",
                "relativity": "Turn relativity off" if self.sim.relativity else "Turn relativity on",
                "einstein": "Test Einstein",
                "circular": "Circular orbit",
                "escape": "Escape speed",
                "vectors": "Hide arrows" if self.show_vectors else "Show arrows",
                "areas": "Hide Kepler areas" if self.show_areas else "Show Kepler areas",
                "kepler": "Test Kepler's law",
                "compare": "Compare methods",
                "csv": "Save data (CSV)"}

    def reference_speed(self):
        """Unit of the speed slider: the circular speed with the real values."""
        body = self.sim.body
        return math.sqrt(G * (body.center.mass + body.mass) / (body.a * (1 - body.e)))

    def sync_sliders(self):
        """Move the sliders to the current settings, without triggering them."""
        sim = self.sim
        ratio = sim.circular_speed / self.reference_speed()
        speed = self.sliders["speed"]
        speed.valmin, speed.valmax = 0.05 * min(1.0, ratio), 1.8 * max(1.0, ratio)
        speed.ax.set_xlim(speed.valmin, speed.valmax)
        if hasattr(speed.poly, "set_x"):          # matplotlib 3.9 and newer
            speed.poly.set_x(speed.valmin)
        else:                                     # older versions draw it as a polygon
            speed.poly.xy[[0, 1, -1], 0] = speed.valmin
        values = {"mass": math.log10(sim.mass_factor),
                  "central": math.log10(sim.central_factor),
                  "speed": sim.v0 / self.reference_speed(),
                  "distance": math.log2(sim.distance_factor),
                  "angle": sim.angle,
                  "steps": math.log10(sim.steps),
                  "playback": math.log2(self.playback),
                  "boost": math.log10(sim.boost)}
        for key, value in values.items():
            self.sliders[key].eventson = False
            self.sliders[key].set_val(value)
            self.sliders[key].eventson = True
        self.label_sliders()

    def label_sliders(self):
        sim = self.sim
        texts = {"mass": f"×{sci(sim.mass_factor)}",
                 "central": f"×{sci(sim.central_factor)}",
                 "speed": f"{sci(sim.v0 / 1000)} km/s",
                 "distance": f"×{sci(sim.distance_factor)}",
                 "angle": f"{sim.angle:.0f}°",
                 "steps": f"{sim.steps:,}",
                 "playback": f"×{sci(self.playback)}",
                 "boost": "×1 (real)" if sim.boost == 1 else f"×{sim.boost:,.0f}"}
        for key, text in texts.items():
            self.sliders[key].valtext.set_text(text)

    def after_change(self):
        """Refresh the whole window after a setting changes."""
        self.sync_sliders()
        for key, text in self.button_labels().items():
            self.buttons[key].label.set_text(text)
        self.fit_view()
        self.update_orbit()
        self.update_panels()
        self.layers, self.need_redraw = None, False
        self.fig.canvas.draw_idle()

    def restart(self):
        """Start again from the beginning with the current settings."""
        self.sim.reset()
        self.after_change()

    # ---------- what happens when you use a control ----------
    def on_body(self, name):
        self.sim.choose(next(body for body in BODIES if body.name == name))
        self.after_change()

    def on_method(self, name):
        self.sim.method = name
        self.restart()

    def on_mass(self, value):
        self.sim.mass_factor = 10 ** value
        self.restart()

    def on_central(self, value):
        self.sim.central_factor = 10 ** value
        self.restart()

    def on_speed(self, value):
        self.sim.v0 = value * self.reference_speed()
        self.restart()

    def on_distance(self, value):
        body = self.sim.body
        lowest = 1.02 * (body.center.radius + body.radius) / (body.a * (1 - body.e))
        self.sim.distance_factor = max(2 ** value, lowest)     # never start inside the center
        self.restart()

    def on_angle(self, value):
        self.sim.angle = float(round(value))
        self.restart()

    def on_steps(self, value):
        self.sim.steps = int(round(10 ** value))
        self.restart()

    def on_playback(self, value):
        self.playback = 2 ** value
        self.label_sliders()
        self.fig.canvas.draw_idle()

    def on_boost(self, value):
        self.sim.boost = float(round(10 ** value))
        self.sim.relativity = True          # using the slider switches Einstein on
        self.restart()

    def on_relativity(self, event=None):
        self.sim.relativity = not self.sim.relativity
        self.restart()

    def on_pause(self, event=None):
        self.running = not self.running
        self.after_change()

    def on_restart(self, event=None):
        self.restart()

    def on_real(self, event=None):
        self.sim.choose(self.sim.body)
        self.after_change()

    def on_gravity(self, event=None):
        sim = self.sim
        if sim.crashed:
            return
        sim.gravity = not sim.gravity
        sim.restarted = True
        if sim.gravity:
            sim.start_orbit()        # a new orbit, from where the body is now
        self.after_change()

    def on_circular(self, event=None):
        self.sim.v0, self.sim.angle = self.sim.circular_speed, 90.0
        self.restart()

    def on_escape(self, event=None):
        self.sim.v0, self.sim.angle = math.sqrt(2) * self.sim.circular_speed, 90.0
        self.restart()

    def on_vectors(self, event=None):
        self.show_vectors = not self.show_vectors
        self.after_change()

    def on_areas(self, event=None):
        self.show_areas = not self.show_areas
        self.after_change()

    # ---------- drawing the orbit ----------
    def shares(self):
        """Both bodies circle their center of mass: center = f1*r, body = f2*r."""
        total = self.sim.M + self.sim.m
        return -self.sim.m / total, self.sim.M / total

    def fit_view(self):
        """Choose the distance unit and the zoom, and draw the exact orbit (dashed)."""
        sim, ax = self.sim, self.ax
        self.unit, self.unit_name = (1e6, "thousand km") if sim.r0 < 0.02 * AU else (AU, "AU")
        f1, f2 = self.shares()
        ox, oy = theory_orbit(sim.orbit, 40 * sim.r0)
        self.theory_line.set_data(f2 * ox / self.unit, f2 * oy / self.unit)
        self.theory_line_center.set_data(f1 * ox / self.unit, f1 * oy / self.unit)
        self.theory_line.set_visible(sim.gravity)
        self.theory_line_center.set_visible(sim.gravity)

        # What must be visible: the orbit (unless it is enormous), the center and the body
        near = np.hypot(ox, oy) <= (80 if sim.orbit.bound else 4) * sim.r0
        xs = np.concatenate([f1 * ox[near], f2 * ox[near], [0.0]])
        ys = np.concatenate([f1 * oy[near], f2 * oy[near], [0.0]])
        x, y = sim.state[0], sim.state[1]
        if (sim.relativity and sim.orbit.bound
                and precession_formula(sim.mu, sim.orbit.a, sim.orbit.e, sim.boost) > 0.03):
            reach = sim.orbit.farthest          # the ellipse turns: leave room on all sides
            xs = np.append(xs, [-f2 * reach, f2 * reach])
            ys = np.append(ys, [-f2 * reach, f2 * reach])
        if not (xs.min() <= f2 * x <= xs.max() and ys.min() <= f2 * y <= ys.max()):
            k = 1.5 * min(1.0, 5 * sim.r0 / math.hypot(x, y))     # follow it, but not forever
            xs = np.append(xs, [f1 * x * k, f2 * x * k])
            ys = np.append(ys, [f1 * y * k, f2 * y * k])
        xs, ys = xs / self.unit, ys / self.unit
        half = 0.56 * max(np.ptp(xs), np.ptp(ys))
        middle_x, middle_y = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        ax.set_xlim(middle_x - half, middle_x + half)
        ax.set_ylim(middle_y - half, middle_y + half)
        self.view = ax.get_xlim(), ax.get_ylim()
        ax.set_xlabel(f"x ({self.unit_name})")
        ax.set_ylabel(f"y ({self.unit_name})")
        self.span = 2 * half

        body, center = sim.body, sim.body.center
        self.center_disk.set_radius(max(center.radius / self.unit,      # real size, or big enough to see
                                        min(0.025 * self.span, 0.6 * sim.r0 / self.unit)))
        self.center_disk.set_facecolor(center.color)
        self.center_disk.set_edgecolor(ACCENT if center is SGR_A else center.color)
        self.center_disk.set_linewidth(1.5)
        self.barycenter.set_visible(sim.m > 0.005 * sim.M)
        self.body_dot.set_color(body.color)
        self.body_dot.set_markersize(13 if sim.m > 1e29 else 6 if body.mass < 1e16 else 9)
        self.trail_line.set_color(body.color)
        self.name_text.set_text(f"{body.name}  orbiting  {center.name}")

    def update_orbit(self):
        """Move everything that moves: body, trail, arrows and Kepler areas."""
        sim, u = self.sim, self.unit
        x, y, vx, vy = sim.state
        r, speed = math.hypot(x, y), math.hypot(vx, vy)
        f1, f2 = self.shares()
        trail = np.array([*sim.trail, (x, y)]) / u
        self.trail_line.set_data(f2 * trail[:, 0], f2 * trail[:, 1])
        self.trail_line_center.set_data(f1 * trail[:, 0], f1 * trail[:, 1])
        px, py = f2 * x / u, f2 * y / u                  # the orbiting body
        self.center_disk.center = (f1 * x / u, f1 * y / u)
        self.body_dot.set_data([px], [py])

        if sim.body.comet:                               # the tail points away from the Sun
            tail = 0.12 * self.span * min(1.0, 3 * sim.r0 / r) ** 2
            self.tail_line.set_data([px, px + tail * x / r], [py, py + tail * y / r])
        else:
            self.tail_line.set_data([], [])

        arrows = self.show_vectors and not sim.crashed
        v_length = 0.12 * self.span * min(2.0, max(0.3, speed / sim.v0))
        f_length = 0.10 * self.span * min(2.0, max(0.3, (sim.r0 / r) ** 2))
        self.set_arrow(self.velocity_arrow, self.velocity_label, arrows,
                       px, py, vx / speed, vy / speed, v_length)
        self.set_arrow(self.force_arrow, self.force_label, arrows and sim.gravity,
                       px, py, -x / r, -y / r, f_length)

        # Kepler's second law: each shaded area takes the same time (T/12)
        sectors = list(sim.sectors)
        if sim.gravity and sim.orbit.bound:
            sectors.append((sim.sector_number, sim.sector_area, [*sim.sector_points, (x, y)]))
        for i, patch in enumerate(self.sector_patches):
            patch.set_visible(self.show_areas and i < len(sectors))
            if patch.get_visible():
                number, _, points = sectors[i]
                patch.set_xy(np.array([(0.0, 0.0), *points]) * (f2 / u))
                patch.set_alpha(0.32 if number % 2 else 0.14)

        left, right = self.ax.get_xlim()
        bottom, top = self.ax.get_ylim()
        if sim.crashed:
            status = "Collision!  Press Restart."
        elif not (left <= px <= right and bottom <= py <= top):
            status = "The body has left the view."
        elif not sim.gravity:
            status = "Gravity is OFF: straight line, constant speed."
        elif sim.relativity and sim.boost > 1:
            status = f"Relativity exaggerated ×{sim.boost:,.0f} (not the real size)"
        elif sim.restarted:
            status = "Gravity is back: a new orbit."
        else:
            status = ""
        self.status_text.set_text(status)
        self.time_text.set_text(f"t = {format_time(sim.t)}" + ("" if self.running else "  (paused)"))

    def set_arrow(self, arrow, label, visible, x, y, ux, uy, length):
        arrow.set_visible(visible)
        label.set_visible(visible)
        arrow.set_position((x, y))
        arrow.xy = (x + length * ux, y + length * uy)
        reach = length + 0.035 * self.span
        label.set_position((x + reach * ux, y + reach * uy))

    # ---------- animation ----------
    def on_close(self, event=None):
        self.timer.stop()
        plt.close("Kepler's third law")        # also close the experiment windows
        plt.close("Compare methods")
        plt.close("Einstein test")

    def on_resize(self, event=None):
        """Scale the text with the window, so that it fits small and large screens."""
        width, height = self.fig.get_size_inches()
        self.scale = min(width / 13, height / 7.3)
        for text, size in self.text_sizes.items():
            text.set_fontsize(size * self.scale)
        for axes in (self.ax, self.ax_energy, self.ax_speed, self.ax_distance):
            axes.tick_params(labelsize=8.5 * self.scale)
        self.layers = None           # the saved pictures have the wrong size now

    def on_draw(self, event):
        """After a full redraw: save a picture of each changing area, then add the moving parts."""
        if event.canvas.is_saving():
            return
        numbers = Bbox([[0.556, 0.0], [0.79, 0.96]]).transformed(self.fig.transFigure)
        areas = [(self.ax.bbox, self.moving),          # the orbit comes first
                 (numbers, [self.results_text, self.explain_text]),
                 (self.ax_energy.bbox, self.energy_lines),
                 (self.ax_speed.bbox, [self.speed_line]),
                 (self.ax_distance.bbox, [self.distance_line])]
        self.layers = [(box, artists, event.canvas.copy_from_bbox(box)) for box, artists in areas]
        for _, artists, _ in self.layers:
            for artist in artists:
                self.fig.draw_artist(artist)

    def blit(self, layers):
        """Redraw only what changed ("blitting"): far faster than redrawing the window."""
        canvas = self.fig.canvas
        for box, artists, picture in layers:
            canvas.restore_region(picture)
            for artist in artists:
                self.fig.draw_artist(artist)
            canvas.blit(box)

    def body_near_edge(self):
        """True if the body is leaving the view and is still close enough to follow."""
        x, y = self.sim.state[0], self.sim.state[1]
        zoomed_by_user = (self.ax.get_xlim(), self.ax.get_ylim()) != self.view
        if zoomed_by_user or math.hypot(x, y) > 5 * self.sim.r0:
            return False
        (px,), (py,) = self.body_dot.get_data()
        (left, right), (bottom, top) = self.ax.get_xlim(), self.ax.get_ylim()
        mx, my = 0.02 * (right - left), 0.02 * (top - bottom)
        return not (left + mx < px < right - mx and bottom + my < py < top - my)

    def tick(self):
        """Called about 30 times a second: advance the physics, then redraw."""
        now = time.perf_counter()
        elapsed = min(now - self.last_time, 0.1)
        self.last_time = now
        sim = self.sim
        if not self.running or sim.crashed:
            return
        sim.run(sim.rate * self.playback * elapsed)
        self.update_orbit()
        if self.body_near_edge():
            self.fit_view()
            self.update_orbit()
            self.need_redraw = True
        numbers_due = sim.crashed or now - self.last_panels > 0.25
        if numbers_due:
            self.last_panels = now
            self.update_panels()         # numbers and charts, 4 times a second
        if self.need_redraw:             # an axis changed: redraw the whole window
            self.layers, self.need_redraw = None, False
        if self.layers is None:
            self.fig.canvas.draw_idle()
        elif numbers_due:
            self.blit(self.layers)
        else:
            self.blit(self.layers[:1])   # only the orbit

    # ---------- results, explanation and charts ----------
    def update_panels(self):
        self.update_results()
        self.explain_text.set_text(self.explanation())
        self.update_charts()

    def update_results(self):
        sim, orbit = self.sim, self.sim.orbit
        x, y, vx, vy = sim.state
        r, speed = math.hypot(x, y), math.hypot(vx, vy)
        K, U, E = sim.energies()
        bound = orbit.bound and sim.gravity
        real_values = (sim.mass_factor == sim.central_factor == sim.distance_factor == 1
                       and sim.angle == 90 and math.isclose(sim.v0, sim.v0_real, rel_tol=1e-3)
                       and not sim.restarted and not (sim.relativity and sim.boost > 1))
        if sim.measured_period and sim.gravity:
            measured = format_time(sim.measured_period)
        else:
            measured = "after one orbit" if bound else "none"
        rows = [("Orbit type", orbit.kind if sim.gravity else "Straight line"),
                ("Eccentricity", f"{orbit.e:.4f}" if sim.gravity else "-"),
                ("Period (theory)", format_time(orbit.period) if bound else "none"),
                ("Period (simulated)", measured)]
        if real_values:
            rows.append(("Period (observed)", format_time(sim.body.period)))
        if sim.relativity and sim.gravity:          # these three come from Newton's formulas
            newton = {"Period (theory)": "Period (Newton)", "Closest distance": "Closest (Newton)",
                      "Farthest distance": "Farthest (Newton)"}
        else:
            newton = {}
        rows.append(("", ""))
        if sim.relativity and sim.gravity:          # relativity rows replace the two masses
            turn = precession_formula(sim.mu, orbit.a, orbit.e, sim.boost) if bound else None
            measured_turn = sim.measured_precession
            if turn is None or orbit.e < 0.005:
                simulated = "-"
            elif math.degrees(turn) < 0.5:
                simulated = "use Test Einstein"       # too small for the live picture
            elif measured_turn is None:
                simulated = "after one orbit"
            else:
                simulated = format_angle(measured_turn)
            lag = (sim.mu / r + speed ** 2 / 2) / C ** 2 * DAY
            rows += [("Turn (formula)", format_angle(turn) if turn else "-"),
                     ("Turn (simulated)", simulated),
                     ("Clock slows by", format_lag(lag))]
        else:
            rows += [("Body mass", f"{sci(sim.m)} kg"),
                     ("Central mass", f"{sci(sim.M)} kg")]
        rows += [("Kinetic energy K", f"{sci(K)} J"),
                 ("Potential energy U", f"{sci(U)} J"),
                 ("Total energy E", f"{sci(E)} J"),
                 ("Energy drift", f"{sci((E - sim.E0) / sim.E_scale * 100, 2)} %" if sim.gravity else "-"),
                 ("Speed", f"{sci(speed / 1000, 4)} km/s"),
                 ("Escape speed here", f"{sci(math.sqrt(2 * sim.mu / r) / 1000, 4)} km/s"),
                 ("Distance", format_distance(r)),
                 ("Closest distance", format_distance(orbit.closest) if sim.gravity else "-"),
                 ("Farthest distance", format_distance(orbit.farthest) if bound else "-")]
        if self.show_areas and sim.gravity and len(sim.sectors) >= 2:
            areas = [area for _, area, _ in sim.sectors]
            spread = (max(areas) - min(areas)) / max(areas) * 100
            size, name = (AU ** 2, "AU²") if self.unit == AU else (1e6, "km²")
            rows.append(("Area per T/12", f"{sci(sum(areas) / len(areas) / size)} {name}"))
            rows.append(("Areas differ by", f"{spread:.3f} %"))
        rows = [(newton.get(name, name), value) for name, value in rows]
        self.results_text.set_text("RESULTS\n" + "\n".join(f"{name:<19}{value}" for name, value in rows))

    def explanation(self):
        """Plain-language notes about the current orbit."""
        sim, orbit = self.sim, self.sim.orbit
        body, center = sim.body, sim.body.center
        notes = [body.note]
        if sim.relativity and sim.gravity:
            return self.relativity_explanation()
        if sim.crashed:
            notes.append(f"COLLISION: the body hit {center.name}. Use more sideways speed "
                         "or start farther away.")
        if not sim.gravity:
            notes.append("No gravity means no force, so the velocity cannot change: the body moves "
                         "in a straight line at constant speed (Newton's first law).")
        else:
            if orbit.kind == "Parabola":
                notes.append("This is exactly the escape speed: total energy is zero and the path "
                             "is a parabola.")
            elif not orbit.bound:
                notes.append("Total energy is positive: the body escapes along a hyperbola and "
                             "never returns.")
            else:
                notes.append("Total energy is negative, so the body is bound and repeats the "
                             "same ellipse.")
            if sim.angle == 90 and not sim.restarted:
                notes.append(f"You launched at {sim.v0 / sim.circular_speed:.2f} × the circular "
                             "speed (1.00 gives a circle, 1.41 escapes).")
            if orbit.bound and orbit.e > 0.005:
                faster = (1 + orbit.e) / (1 - orbit.e)
                notes.append(f"Kepler's 2nd law: it moves {faster:.2f} × faster at the closest "
                             "point than at the farthest one.")
            if orbit.bound and orbit.closest <= sim.r_min:
                notes.append("The closest point is inside the center, so this ends in a collision.")
        if sim.m < 0.01 * sim.M:
            notes.append("The body is far lighter than the center, so changing its mass barely "
                         "changes the orbit: light bodies all fall the same way (Galileo).")
        else:
            notes.append("The body is not tiny next to the center, so both circle their common "
                         "center of mass (+). Astronomers find exoplanets from this wobble.")
        if center is SGR_A:
            notes.append("Near a black hole, Newton is not enough. Turn relativity on and see.")
        if sim.method == "Euler":
            notes.append("Euler's method adds a little energy at every step, so the orbit slowly "
                         "spirals outward. That is a numerical error, not physics.")
        return "WHAT DOES IT MEAN?\n\n" + "\n".join(
            textwrap.fill(note, 43, initial_indent="• ", subsequent_indent="  ") for note in notes)

    def relativity_explanation(self):
        sim = self.sim
        notes = ["Einstein: mass curves space and time. Near the center the pull is a bit "
                 "stronger than Newton's.",
                 "So the ellipse does not close: its closest point turns a little each orbit "
                 "(precession).",
                 "Dashed line: Newton's orbit. Solid line: with Einstein's correction.",
                 "Clocks run slower deep in gravity and at high speed (time dilation)."]
        if sim.boost > 1:
            notes.append(f"The effect is EXAGGERATED ×{sim.boost:,.0f} so that you can see it. "
                         "The formula is only accurate while the turn is small.")
        else:
            notes.append("This is the real size, far too small to see. Try the Relativity boost "
                         "slider, or press Test Einstein.")
        if sim.crashed:
            notes.append("CAPTURED or collided: the body came too close to the center.")
        return "WHAT DOES IT MEAN?\n\n" + "\n".join(
            textwrap.fill(note, 43, initial_indent="• ", subsequent_indent="  ") for note in notes)

    def update_charts(self):
        sim = self.sim
        data = np.array(sim.history)             # columns: t, K, U, E, speed, distance
        unit, unit_name = time_unit(sim.reference_period)
        t = data[:, 0] / unit
        peak = np.abs(data[:, 1:4]).max()
        power = math.floor(math.log10(peak)) if peak > 0 else 0
        energy = data[:, 1:4] / 10.0 ** power
        for line, column in zip(self.energy_lines, (0, 1, 2)):
            line.set_data(t, energy[:, column])
        self.speed_line.set_data(t, data[:, 4] / 1000)
        self.distance_line.set_data(t, data[:, 5] / self.unit)

        # The time axis moves in steps of half a period, so it rarely needs a full redraw
        period = sim.reference_period / unit
        step = period / 2
        times = (math.floor(t[0] / step) * step,
                 math.ceil(max(t[-1], t[0] + period) / step - 1e-6) * step)
        self.set_chart(self.ax_energy, times, min(energy.min(), 0), max(energy.max(), 0),
                       f"Energy (×10{str(power).translate(SUPERSCRIPTS)} J)", pad=17)
        self.set_chart(self.ax_speed, times, 0, data[:, 4].max() / 1000, "Speed (km/s)")
        self.set_chart(self.ax_distance, times, 0, data[:, 5].max() / self.unit,
                       f"Distance ({self.unit_name})")
        self.ax_distance.set_xlabel(f"time ({unit_name})")

    def set_chart(self, chart, times, low, high, title, pad=6):
        """Change a chart's axes only when needed, because that requires a full redraw."""
        bottom, top = chart.get_ylim()
        fits = bottom <= low and high <= top <= bottom + 2 * (high - low)
        if not fits or chart.get_xlim() != times or chart.get_title() != title:
            room = 0.2 * (high - low)
            chart.set_xlim(times)
            chart.set_ylim(low - room if low < 0 else 0, high + room)
            chart.set_title(title, fontsize=9.5 * self.scale, pad=pad * self.scale)
            self.need_redraw = True

    # ---------- experiments ----------
    def test_kepler(self, event=None):
        """Measure every planet's period by simulation, then test T² ∝ a³."""
        planets = sorted((b for b in BODIES if b.center is SUN and not b.comet), key=lambda b: b.a)
        a = np.array([b.a / AU for b in planets])
        T = np.array([measure_period(SUN.mass, b.mass, b.a, b.e) / YEAR for b in planets])
        slope, intercept = np.polyfit(np.log10(a), np.log10(T), 1)     # least squares line

        print("\nKEPLER'S THIRD LAW TEST")
        print(f"{'planet':<10}{'a (AU)':>9}{'simulated T (years)':>22}{'observed':>11}")
        for body, ai, Ti in zip(planets, a, T):
            print(f"{body.name:<10}{ai:>9.3f}{Ti:>22.3f}{body.period / YEAR:>11.3f}")
        print(f"slope of log T against log a: {slope:.4f}   (theory: 1.5)")

        figure = plt.figure("Kepler's third law", figsize=(7.5, 5.5), clear=True)
        ax = figure.add_subplot()
        line = np.array([a.min() / 1.3, a.max() * 1.3])
        ax.loglog(line, 10 ** intercept * line ** slope, color=ORANGE, lw=1.5,
                  label=f"best fit: slope = {slope:.4f}")
        ax.loglog(a, T, "o", color=BLUE, ms=8, label="periods measured by the simulation")
        for body, ai, Ti in zip(planets, a, T):
            ax.annotate(body.name, (ai, Ti), textcoords="offset points", xytext=(8, -9))
        ax.set_title("Kepler's third law: T² ∝ a³   (theory: slope 1.5)")
        ax.set_xlabel("semi-major axis a (AU)")
        ax.set_ylabel("orbital period T (years)")
        ax.grid(True)
        ax.legend()
        figure.tight_layout()
        figure.canvas.draw_idle()
        figure.show()

    def test_einstein(self, event=None):
        """Measure the precession by simulation and compare it with Einstein's formula."""
        names = ["Mercury", "Venus", "Earth", "Mars", "Star S2"]
        rows = []
        print("\nEINSTEIN TEST: how far the closest point of the orbit turns")
        print(f"{'body':<9}{'simulated':>14}{'formula':>14}   unit")
        for name in names:
            body = next(b for b in BODIES if b.name == name)
            M, m, a, e = body.center.mass, body.mass, body.a, body.e
            # subtracting a Newtonian run removes the tiny errors of the computer
            turn = (measure_precession(M, m, a, e) - measure_precession(M, m, a, e, relativity=False))
            formula = precession_formula(G * (M + m), a, e)
            if name == "Star S2":
                scale, unit = math.degrees(1) * 60, "arcmin per orbit"
            else:
                scale, unit = math.degrees(1) * 3600 * 100 * YEAR / body.period, "arcsec per century"
            rows.append((name, turn * scale, formula * scale, unit))
            print(f"{name:<9}{turn * scale:>14.3f}{formula * scale:>14.3f}   {unit}")

        figure = plt.figure("Einstein test", figsize=(9, 5), clear=True)
        ax = figure.add_subplot()
        planets = rows[:4]
        x = range(len(planets))
        ax.plot(x, [row[2] for row in planets], "o", ms=16, mfc="none", mec=ORANGE, mew=2,
                label="Einstein's formula")
        ax.plot(x, [row[1] for row in planets], "o", ms=7, color=BLUE, label="measured by the simulation")
        for i, row in enumerate(planets):
            ax.annotate(f'{row[1]:.2f}"', (i, row[1]), textcoords="offset points", xytext=(14, -3))
        ax.set_xticks(list(x), [row[0] for row in planets])
        ax.set_xlim(-0.5, len(planets) - 0.3)
        ax.set_ylim(0, 1.2 * planets[0][2])
        ax.set_ylabel("precession (arcseconds per century)")
        ax.set_title("General relativity: the orbit slowly turns")
        s2 = rows[4]
        ax.text(0.98, 0.62, f"Star S2 around the black hole:\n"
                            f"simulation {s2[1]:.2f} arcmin per orbit\n"
                            f"formula {s2[2]:.2f} arcmin per orbit",
                transform=ax.transAxes, ha="right")
        ax.grid(True)
        ax.legend(loc="upper right")
        figure.tight_layout()
        figure.canvas.draw_idle()
        figure.show()

    def compare(self, event=None):
        """Run the three numerical methods on the same orbit and compare their errors."""
        sim = self.sim
        results = compare_methods(sim.state0, sim.mu, sim.r_min)
        figure = plt.figure("Compare methods", figsize=(8, 5), clear=True)
        ax = figure.add_subplot()
        print(f"\nNUMERICAL METHODS: {sim.body.name}, 10 orbits, 500 steps per orbit")
        for method, color in (("Euler", "#9887ef"), ("Velocity Verlet", "#d28e05"),
                              ("Runge-Kutta 4", AQUA)):
            times, errors = results[method]
            if errors:
                ax.semilogy(times, errors, color=color, lw=2,
                            label=f"{method}: largest error {sci(max(errors), 2)} %")
                print(f"  {method:<16} largest energy error: {max(errors):.2g} %")
        ax.set_title(f"Energy error of three methods ({sim.body.name}, 500 steps per orbit)")
        ax.set_xlabel("time (orbits)")
        ax.set_ylabel("relative energy error (%)")
        ax.grid(True)
        if ax.lines:
            ax.legend()
        figure.tight_layout()
        figure.canvas.draw_idle()
        figure.show()

    def save_csv(self, event=None):
        """Save the recorded values to a file that Excel can open."""
        path = Path(__file__).resolve().with_name("cosmos_lab_data.csv")
        with open(path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["time_s", "kinetic_J", "potential_J", "total_J",
                             "speed_m_s", "distance_m"])
            writer.writerows(self.sim.history)
        print(f"Saved {path}")
        self.buttons["csv"].label.set_text("Saved!")
        self.fig.canvas.draw_idle()


def main():
    app = App()          # keep a reference, so the window stays interactive
    plt.show()


if __name__ == "__main__":
    main()

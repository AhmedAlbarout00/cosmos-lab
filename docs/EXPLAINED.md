# COSMOS LAB: full explanation

Ahmed Aziz Mohammed Albarout · December 2026

## The idea in one paragraph

COSMOS LAB is a Python program that shows how a small body, such as a planet or a spacecraft, moves around a bigger body, such as the Sun. It is one file, cosmos_lab.py, with 1,314 lines. It uses two libraries: matplotlib for the window and numpy for the numbers. The user chooses one of 13 bodies, changes its mass and starting speed, and watches the orbit on screen. The program calculates the energy and the period of each orbit, and compares the simulation with the exact formulas of Kepler and Einstein. It can also save the results to a CSV file.

The program solves Newton’s equations step by step with three numerical methods: Euler, Velocity Verlet and Runge-Kutta 4. The user can compare their accuracy. Version 1.1 adds the main correction from Einstein’s general relativity for a body that does not spin. To run it, install Python 3.8 or newer, run pip install matplotlib, then run python cosmos_lab.py. The project needs no internet connection.

The project joins five subjects: physics, astronomy, mathematics, programming and computer science.

## Physics: what gravity does

Gravity pulls every two bodies toward each other. The pull is stronger when the bodies are heavier and weaker when they are farther apart. Newton wrote this as one formula: the force equals G times the two masses divided by the square of the distance.

A body moving around another one does not fall straight in, because it also moves sideways. Gravity bends its path all the time. The result is a closed loop called an **orbit**. For most orbits the loop is an ellipse, which is a stretched circle.

Three quantities describe every orbit in the program:

| Term   | Meaning in simple words                                                                       | Symbol    |
|--------|-----------------------------------------------------------------------------------------------|-----------|
| Mass   | How much matter the body has                                                                  | m, M (kg) |
| Energy | Motion energy plus gravity energy. If it is negative, the body stays bound and keeps orbiting | E (J)     |
| Period | Time for one full trip around the orbit                                                       | T (s)     |

Two facts from astronomy the program checks:

- **Kepler’s first law:** orbits are ellipses with the big body at one focus.

- **Kepler’s third law:** the square of the period grows with the cube of the orbit size. A planet twice as far away takes about 2.8 times longer to circle the Sun.

## Math: the equations and how the computer solves them

The program uses two bodies only. Let r be the vector from the big body to the small one. Newton’s law gives the acceleration of the small body:

$$\overrightarrow{a} = - \frac{\mu\text{ }\overrightarrow{r}}{|\overrightarrow{r}|^{3}},\text{\quad\quad}\mu = G\text{ }(M + m)$$

In words: the acceleration points at the big body, and it gets smaller with the square of the distance. The cube in the formula appears only because the position vector r has length r, so dividing it by r cubed leaves a pull of size 1/r squared. The computer cannot solve this equation with a single formula for every case, so it solves it in small steps. Each step moves time forward by a tiny amount, called dt, and updates position and speed.

The program offers three methods. Each one is a different way to take a step:

| Method          | Idea in plain words                                                         | Accuracy                           |
|-----------------|-----------------------------------------------------------------------------|------------------------------------|
| Euler           | Assume the speed stays the same during the step                             | Lowest. Energy slowly drifts       |
| Velocity Verlet | Use the average of the acceleration at the start and at the end of the step | Good. Energy stays nearly constant |
| Runge-Kutta 4   | Check the slope four times inside each step and average them                | Very high                          |

Two more ideas keep the simulation honest:

- **Smaller steps near the center.** Close to the big body the pull is strong, so the step is made shorter there. This is the advance function in the code.

- **Energy check.** The program computes the total energy at every step. Energy should stay constant, so any drift shows how accurate the simulation is. The “Compare methods” button draws this drift for each method.

The program also uses the exact formulas of Kepler to compare with the simulation. For an ellipse with semi-major axis a:

$$T = 2\pi\sqrt{\frac{a^{3}}{\mu}},\text{\quad\quad}E = \frac{1}{2}v^{2} - \frac{\mu}{r}$$

The first formula gives the period T. The second gives the energy per unit mass. If E is negative, the body is bound and stays on an ellipse. If E is zero or positive, the body escapes.

## Programming: how the code is organized

The program is one Python file, cosmos_lab.py, of 1,314 lines. It has four parts, and each part has one job. Keeping the physics apart from the window makes the code easier to test and to explain.

| Part                    | Job                                          | Main names                                            |
|-------------------------|----------------------------------------------|-------------------------------------------------------|
| 1. Constants and data  | Store the constants of nature and the bodies | G, C, Center, Body, BODIES                            |
| 2. Physics and numbers | Compute forces, steps, orbits and periods    | acceleration, verlet_step, rk4_step, orbital_elements |
| 3. Simulation          | Hold the current state and advance time      | Simulation, step, run                                 |
| 4. Window              | Draw the orbit, buttons, sliders and charts  | App, tick, test_kepler                                |

A small example from part 2 shows how a formula becomes code:

```python
def acceleration(x, y, mu, k=0.0):
    """Gravitational acceleration, pointing toward the central body."""
    r = math.hypot(x, y)            # distance from the center
    pull = -mu / r ** 3 * (1 + k / r ** 2)
    return pull * x, pull * y       # split the pull into x and y parts
```

The body’s state is four numbers: position x and y, and speed vx and vy. Each step takes the state, calculates the new one, and returns it.

**How the window reacts.** Matplotlib, a plotting library, draws the window. A timer calls the tick function about 30 times each second. Each call does three things: it advances the physics by the elapsed time, it updates the drawing, and it refreshes the numbers 4 times each second. Buttons and sliders call small functions such as on_mass or on_speed. When the user moves a slider, the program changes the setting and restarts the orbit from the new values.

**Why the drawing is fast.** Redrawing the whole window 30 times a second is slow. The program redraws the background once and then updates only the moving parts. This technique is called blitting.

**Words to know:**

- **Function:** a named block of code that takes inputs and returns an output.

- **Class:** a blueprint that groups data and functions, such as Simulation.

- **Loop:** code that repeats, such as the timer that runs tick again and again.

- **Test:** a function that checks a result against a known answer, such as test_kepler.

## Einstein’s general relativity (version 1.1)

Newton says gravity is a force. Einstein says gravity is the bending of space and time by mass, and bodies follow the straightest possible paths through that bending. For most orbits the two theories give almost the same answer. The small difference is what version 1.1 adds.

The program adds the main correction for an orbit around a body that does not spin. It shows three effects.

**Effect 1: the orbit turns (precession).** In Newton’s theory an ellipse closes on itself. In Einstein’s theory the closest point slowly rotates, so the next orbit starts a little further around. The formula per orbit is:

$$\Delta\varphi = \frac{6\pi GM}{c^{2}\text{ }a\text{ }(1 - e^{2})}$$

In words: the turn is bigger when the body is heavier, when the orbit is smaller, and when the orbit is more stretched. The symbol c is the speed of light.

The program checks this by simulation. The results match the formula:

| Body    | Simulated turn (arcseconds per century) | Formula | Observed (approximate) |
|---------|-----------------------------------------|---------|------------------------|
| Mercury | 42.97                                   | 42.97   | about 43               |
| Venus   | 8.63                                    | 8.63    | about 8.6              |
| Earth   | 3.84                                    | 3.84    | about 3.8              |
| Mars    | 1.35                                    | 1.35    | about 1.4              |

Mercury’s extra turn of about 43 arcseconds per century was one of the first proofs of general relativity. The program’s Star S2 test gives about 12 arcminutes per orbit, close to the formula.

**Effect 2: clocks run slower near mass (time dilation).** The program shows how much a clock on each body slows down, compared with a clock far from the center. The formula used is:

$$\frac{\Delta\tau}{\Delta t} \approx 1 - \frac{1}{c^{2}}\left( \frac{GM}{r} + \frac{v^{2}}{2} \right)$$

In words: deep in a gravity well, or moving fast, time passes more slowly. GPS satellites must correct for this effect every day, or their position errors grow quickly.

**Effect 3: the force changes.** The program changes Newton’s pull by a factor of 1 + 3h²/(c²r²), where h is the angular momentum per unit mass. This factor is what makes the orbit turn. Its size is controlled by the constant k = 3h²/c².

**Why the picture exaggerates.** The real turn of Star S2 is about 12 arcminutes per orbit. That is too small to see. The “Relativity boost” slider multiplies the effect, for example by 20, so the eye can see it. The program labels the boost on screen. Always say that the picture is exaggerated.

## How to run the program and a 2-minute demo

You need Python 3.8 or newer, and the matplotlib library. Install it once with pip install matplotlib, then run python cosmos_lab.py.

Demo script, in order:

1.  Keep **Earth** and press **Play**. Point out that the orbit is an ellipse and that the trail stays inside the window.

2.  Press **Show Kepler areas**. Explain that equal areas are swept in equal times, which is Kepler’s second law.

3.  Change **Body mass** and watch Earth’s period stay almost the same, because the Sun is much heavier.

4.  Press **Test Kepler’s law**. Explain the straight line on the log plot: its slope is 1.5, which is the cube law T² ∝ a³.

5.  Choose **Star S2**, press **Turn relativity on**, then raise the **Relativity boost** slider to 20. Show that the orbit turns, and say the picture is exaggerated.

6.  Press **Test Einstein**. Read the table in the results panel and compare the simulated turn with the formula.

7.  Press **Compare methods**. Show that Runge-Kutta 4 keeps energy almost constant, while Euler drifts.

8.  Finish with **Save data (CSV)** to show that the results can be exported.

## Questions about the project

**Why did you build this?**  
I wanted a tool that connects what I study in physics and mathematics with programming. Simulating a system and then checking it against theory teaches both subjects at once.

**What is the main idea of the project?**  
It simulates a body moving under gravity, then checks the simulation against the exact formulas of Kepler and Einstein. If the two agree, the code is probably correct.

**What did you personally write?**  
I came up with the initial idea, set the objectives and then expanded them. I identified the physical laws to be used, determined how they would be applied, and defined their scope within the project. I consulted several sources, selected the programming language and scientific libraries, and established the program’s limitations before testing the results. I used artificial intelligence to write most of the code in order to save time and reduce errors as much as possible. I also used it to obtain detailed explanations of the physical laws included in the project. I verified the results using well-established mathematical formulas, and I am able to explain every part of the code.

**Why Python?**  
Python is easy to read, and its scientific libraries, numpy and matplotlib, are standard in research.

**What is the hardest part?**  
Keeping the simulation accurate. A small step size is slow, and a large one makes the energy drift. The program adjusts the step size near the center and offers three methods so the user can see the difference.

**What does the relativity test prove?**  
It shows that the simulation reproduces the known precession of Mercury and of the other planets. It does not prove general relativity. It shows that the code correctly implements one of Einstein’s predictions.

**Why did you use the approximation 1 + 3h²/(c²r²)?**  
It is the standard correction for a non-spinning body, derived from Einstein’s equations. The program applies it to a light body orbiting a much heavier one, as the planets do. It is less accurate when the two masses are similar, and it does not model rotating black holes.

**What would you improve next?**  
Add light bending and a three-body mode, so that more than two bodies interact.

## What the program does not do, and how AI helped

**Limits, stated plainly:**

- It is not full general relativity. It models only the main correction for a body orbiting a non-spinning mass.

- It does not model light bending, gravitational waves, rotating black holes or the expansion of the universe.

- It has only two bodies at a time. Real systems with three or more bodies have no simple exact solution.

- The boost slider exaggerates the relativity effect. The exaggerated picture is for seeing the effect, not for measuring it.

**How AI helped.** An AI assistant, Claude, wrote much of the code and explained the physics in order to save time and reduce errors as much as possible, and I tested and checked the results.

## Sources

The formulas are standard results of Newton’s and Einstein’s theories, and the planet data come from the sources named in the code comments:

- Planet data: NASA Planetary Fact Sheet, named in the code comments in cosmos_lab.py.

- Star S2 and Alpha Centauri data: Wikipedia, named in the same comments.

- The reference for the relativity work is the link in the README: https://arxiv.org/abs/2004.07187

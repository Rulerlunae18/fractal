# Fractal Explorer: Complex Variables Study

An interactive Python application for visualizing and exploring fractal sets in the complex plane. This project was developed as part of the **"Higher Mathematics"** curriculum at Igor Sikorsky Kyiv Polytechnic Institute (KPI).

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyQt5](https://img.shields.io/badge/GUI-PyQt5-green.svg)
![Numba](https://img.shields.io/badge/Performance-Numba_JIT-orange.svg)

## Features

* **11 Fractal Types:** Mandelbrot, Julia, Burning Ship, Multibrot, Tricorn, Phoenix, Newton, Lambda, Nova, Buffalo, and Celtic.
* **High Performance:** Powered by **Numba JIT compilation** and parallel processing (`prange`), enabling smooth exploration even at high iteration counts.
* **Interactive Controls:**
    * `Left Click + Drag`: Zoom into a selected rectangular area.
    * `Mouse Wheel`: Dynamic zoom at the cursor position.
    * `Right Click + Drag`: Real-time panning (navigation).
    * `Arrow Keys`: Fine-tuned movement.
* **Customization:** 6 vibrant color palettes (Viridis, Fire, Rainbow, etc.) and adjustable parameters (Max iterations, power, escape radius).
* **Export:** Save high-resolution fractal images as PNG or JPG.

---

## Mathematical Background

The application visualizes the escape-time algorithm for iterative sequences in the complex plane:

$$z_{n+1} = f(z_n) + c$$

Each fractal type utilizes unique transition logic. For example, the **Newton Fractal** implements Newton's method for finding roots of the polynomial $z^p - 1 = 0$:

$$z_{n+1} = z_n - \frac{f(z_n)}{f'(z_n)}$$

---

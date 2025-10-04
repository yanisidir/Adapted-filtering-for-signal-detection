```markdown
# Adapted Filtering for Signal Detection

[![Python](https://img.shields.io/badge/python-≥3.9-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-requirements.txt-green.svg)](./requirements.txt)

This repository contains a set of scripts implementing **matched filtering** for signal detection in different contexts, starting from simple simulated signals up to real gravitational wave data from LIGO.  

The project was carried out as part of an advanced signal processing/physics assignment.

---

## 📂 Repository structure

```

Adapted filtering for signal detection/
│
├── 1_simple_signal_white_noise.py
├── 2_complex_signal_colored_noise.py
├── 3_comparison_with_scipy.py
├── 4_LIGO_application.py
├── figures/
└── README.md

````

---

## 📘 Contents

### 1.1 Simple Signal and White Gaussian Noise
- Simulates a **radar echo**: sinusoidal pulse reflected by a target at random distance.
- Adds **white Gaussian noise**.
- Implements **manual matched filter** by cross-correlation.
- Detects the target and estimates the distance.
- Compares SNR threshold detection with the true distance.

---

### 1.2 Complex Signal and Colored Gaussian Noise
- Builds a **synthetic energy deposition pulse** (linear rise + exponential decay).
- Constructs a more realistic signal as a sum of three shifted pulses.
- Simulates **colored Gaussian noise** using a power-law PSD.
- Estimates the **noise covariance matrix** and applies the **generalized matched filter**.
- Studies the impact of the PSD spectral index γ on the SNR.

---

### 1.3 Comparison With Dedicated Libraries
- Compares the **custom correlation implementation** with `scipy.signal.correlate`.
- Benchmarks execution time using the `time` module.
- Estimates **CO₂ emissions** with [`codecarbon`](https://mlco2.github.io/codecarbon/) for both methods.
- Plots and analyzes performance vs energy consumption.

---

### 2. Application to LIGO Data
- Downloads and analyzes real data from the **GW150914** gravitational wave event (Hanford detector, H1).
- Applies a **high-pass filter** (>15 Hz).
- Estimates the **noise PSD** with Welch’s method.
- Generates gravitational waveforms with PyCBC (`SEOBNRv4_opt` approximant).
- Applies matched filtering to detect the signal and compute the SNR.
- Sweeps binary masses (10–50 M⊙) to find the best match.
- Compares results with the published LIGO discovery paper.

---

## ⚙️ Requirements

The scripts use **Python 3.x** and the following packages:

- `numpy`
- `matplotlib`
- `scipy`
- `pycbc`
- `codecarbon` (optional, for CO₂ emissions tracking)

You can install dependencies with:

```bash
pip install numpy matplotlib scipy pycbc codecarbon
````

---

## ▶️ Usage

Clone the repository:

```bash
git clone https://github.com/yanisidir/Adapted-filtering-for-signal-detection.git
cd Adapted-filtering-for-signal-detection
```

Run each script independently:

```bash
python 1_simple_signal_white_noise.py
python 2_complex_signal_colored_noise.py
python 3_comparison_with_scipy.py
python 4_LIGO_application.py
```

Plots will be displayed and saved as `.png` in figures directory.

---

## 📊 Results Highlights

* **1.1**: Successful recovery of the radar pulse buried in white noise.
* **1.2**: Detection in colored noise is possible using the covariance-based matched filter.
* **1.3**: SciPy’s `correlate` is faster and more energy efficient than the naive Python implementation.
* **2**: The LIGO event GW150914 is clearly detected, with SNR ≈ 20–25 depending on the waveform parameters. The optimal binary mass is close to the published values (~36 and ~29 M⊙).

---

## 📚 References

* PyCBC documentation: [https://pycbc.org](https://pycbc.org)
* LIGO Scientific Collaboration, *Observation of Gravitational Waves from a Binary Black Hole Merger*, PRL 116, 061102 (2016).
* LIGO Scientific Collaboration, *Properties of the Binary Black Hole Merger GW150914*, PRL 116, 241102 (2016).

---

## 📝 License

This project is for **educational and research purposes**.
Feel free to use, modify, and share.

```


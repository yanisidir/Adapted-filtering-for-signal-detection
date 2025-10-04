#!/usr/bin/env python
# coding: utf-8

import numpy as np
import matplotlib.pyplot as plt

# --- Basic setup ---
# Random distance uniformly distributed between 200 m and 400 m
d = np.random.uniform(200.0, 400.0)

# Time vector: 1000 samples from 0 to 3 microseconds
t = np.linspace(0.0, 3e-6, 1000)
ts = t[1] - t[0]  # sampling step (seconds)

# Physical constants and radar parameters
c = 3.0e8                       # speed of light (m/s)
Ge, Gr, sigma = 1.0, 1.0, 1.0   # gains and radar cross-section
f = 2.0e7                       # frequency (Hz)
w = 2.0e-7                      # pulse duration (s)
Ae = 3.0e5                      # emitted amplitude (W^0.5)
lam = c / f                     # wavelength (m)
Pe = Ae**2                      # emitted power (W)

# --- Functions required by the assignment ---

def get_delta_t(distance_m: float) -> float:
    """Return echo time-of-flight (two-way) for a target at 'distance_m'."""
    return 2.0 * distance_m / c

def get_distance_from_time(t_echo: float) -> float:
    """Return distance from echo detection time 't_echo' (two-way travel)."""
    return 0.5 * t_echo * c

def get_amplitude(Pe: float, Ge: float, Gr: float, lam: float, sigma: float, d: float) -> float:
    """Return received amplitude from the radar equation assuming P = A^2."""
    # Pr = Pe * (Ge*Gr*lam^2*sigma) / ((4*pi)^3 * d^4)
    Pr = Pe * (Ge * Gr * lam**2 * sigma) / (((4.0 * np.pi)**3) * d**4)
    # Amplitude is sqrt(power)
    return np.sqrt(Pr)

def get_template(A: float, f: float, w: float, ts: float) -> np.ndarray:
    """Return a sinusoidal template of amplitude A, frequency f, duration w, sampled with step ts."""
    x = np.arange(0.0, w, ts)
    return A * np.sin(2.0 * np.pi * f * x)

def get_received_pulse(d: float, t: np.ndarray, f: float, w: float, A: float) -> np.ndarray:
    """
    Return the noiseless received signal over time grid 't':
    a sinusoidal pulse starting at echo time tr = get_delta_t(d).
    Handles clipping if the pulse would extend past the end of 't'.
    """
    y = np.zeros_like(t)
    tr = get_delta_t(d)                         # echo arrival time
    ind = int(np.argmin(np.abs(t - tr)))        # nearest sample index to tr
    template = get_template(A, f, w, t[1] - t[0])
    L = template.size

    # Insert the template with clipping at the end if necessary
    start = ind
    end = min(ind + L, y.size)
    if start < y.size and end > start:
        y[start:end] = template[:end - start]
    return y

def correlation(data: np.ndarray, template: np.ndarray) -> np.ndarray:
    """
    Manual cross-correlation in 'valid' mode (discrete matched filter output),
    implemented without np.correlate.
    Returns an array of length N - M + 1 where
      out[i] = sum_{k=0..M-1} data[i+k] * template[k]
    """
    N = data.size
    M = template.size
    if M > N:
        return np.array([], dtype=float)

    out = np.empty(N - M + 1, dtype=float)
    # Simple and explicit sliding dot product
    for i in range(N - M + 1):
        out[i] = np.dot(data[i:i+M], template)
    return out

# --- Generate signals ---

# Noiseless received signal using the radar equation
A_received = get_amplitude(Pe, Ge, Gr, lam, sigma, d)
sig = get_received_pulse(d, t, f, w, A_received)

# White Gaussian noise with std = 1 W^0.5
noise_std = 1.0
noise = np.random.normal(0.0, noise_std, t.size)

# Final data vector (as requested by the assignment)
data = sig + noise

from pathlib import Path

out = Path("figures")
out.mkdir(exist_ok=True)

# --- Plot raw data ---
fig, ax = plt.subplots()
ax.plot(t, data)
ax.set_title("Data (signal + white Gaussian noise)")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude (W$^{1/2}$)")
fig.savefig(out / "data_signal.png", dpi=300, bbox_inches="tight")
plt.show()
# plt.close(fig)

# --- Matched filtering / cross-correlation ---

# Searched template: same f and w, unit amplitude (A = 1 W^0.5)
template = get_template(1.0, f, w, ts)

# Filter both the data and a pure-noise realization to estimate noise std after filtering
y = correlation(data, template)
y_noise = correlation(noise, template)

# SNR estimate: normalize by the std of the noise output after filtering
snr = y / np.std(y_noise)

# Time axis for the 'valid' correlation output (aligned to the start index)
t_valid = t[:len(snr)]

# --- Plot SNR ---
fig2, ax2 = plt.subplots()
ax2.plot(t_valid, snr)
ax2.axhline(3.0, linestyle="--", label="Detection threshold (SNR=3)")
ax2.set_title("SNR after matched filtering (manual correlation)")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("SNR")
ax2.legend()
fig2.savefig(out / "snr.png", dpi=300, bbox_inches="tight") 
plt.show()
# plt.close(fig2)

# --- Detection and distance estimate ---
print("Sampling step ts =", ts, "s")

if np.max(snr) > 3.0:
    idx = int(np.argmax(snr))
    t_det = float(t_valid[idx])
    d_est = get_distance_from_time(t_det)
    print(f"Detection: SNR_max = {np.max(snr):.2f}")
    print("Estimated detection time:", t_det, "s")
    print("Estimated distance:", d_est, "m | True distance:", d, "m")
else:
    print("No detection (SNR <= 3).")

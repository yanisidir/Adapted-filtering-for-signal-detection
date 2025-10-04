#!/usr/bin/env python
# coding: utf-8

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate
from time import time
from pathlib import Path


try:
    from codecarbon import EmissionsTracker
    CODECARBON_OK = True
except Exception:
    CODECARBON_OK = False
    class EmissionsTracker:  # fallback neutre
        def __init__(self, *a, **k): pass
        def start(self): pass
        def stop(self): pass
        @property
        def final_emissions(self): return 0.0

# =========================
# --- Répertoire des figures
# =========================
outdir = Path("figures")
outdir.mkdir(exist_ok=True)

# =========================
# --- Utilitaires communs
# =========================
def correlation_valid_maison(data: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """
    Corrélation croisée 'valid' faite maison:
      out[i] = sum_{k=0..M-1} data[i+k] * filt[k]
    Longueur: N - M + 1
    """
    N = data.size
    M = filt.size
    if M > N:
        return np.array([], dtype=float)
    out = np.empty(N - M + 1, dtype=float)
    for i in range(N - M + 1):
        out[i] = np.dot(data[i:i+M], filt)
    return out

def generate_pulse(A: float, tau: float, t: np.ndarray) -> np.ndarray:
    """Pulse en énergie: montée linéaire (pente A) puis décroissance exp de cste tau."""
    return A * t * np.exp(-t / tau)

def get_template(A: float, f: float, w: float, ts: float) -> np.ndarray:
    """Gabarit sinusoïdal de durée w et pas ts."""
    x = np.arange(0.0, w, ts)
    return A * np.sin(2.0 * np.pi * f * x)

def get_delta_t(d: float, c: float = 3.0e8) -> float:
    return 2.0 * d / c

def get_distance_from_time(t_echo: float, c: float = 3.0e8) -> float:
    return 0.5 * t_echo * c

def get_amplitude(Pe: float, Ge: float, Gr: float, lam: float, sigma: float, d: float) -> float:
    """A = sqrt(P), avec Pr = Pe * (Ge*Gr*lam^2*sigma) / ((4π)^3 d^4)."""
    Pr = Pe * (Ge * Gr * lam**2 * sigma) / (((4.0 * np.pi)**3) * d**4)
    return np.sqrt(Pr)

def get_received_pulse(d: float, t: np.ndarray, f: float, w: float, A: float) -> np.ndarray:
    """Signal reçu (sans bruit) inséré à t_r = 2d/c sur la grille temporelle t, avec clipping si besoin."""
    y = np.zeros_like(t)
    ts = t[1] - t[0]
    tr = get_delta_t(d)
    ind = int(np.argmin(np.abs(t - tr)))
    template = get_template(A, f, w, ts)
    L = template.size
    start, end = ind, min(ind + L, y.size)
    if start < y.size and end > start:
        y[start:end] = template[:end - start]
    return y

def generate_PSD_from_fftfreq(freqs: np.ndarray, gamma: float, f0: float = 10.0) -> np.ndarray:
    """PSD(f) = (|f|/f0)^gamma + 1, longueur = len(freqs), cohérente FFT."""
    psd = (np.abs(freqs) / f0) ** gamma + 1.0
    # Valeur en f=0: copie de la première fréquence positive pour éviter 0/0^gamma
    if freqs.size > 1:
        pos = np.where(freqs > 0)[0]
        if pos.size:
            psd[0] = psd[pos[0]]
    return psd

def generate_bruit_colore(N: int, psd: np.ndarray) -> np.ndarray:
    """Bruit coloré: FFT(white) * sqrt(PSD) -> IFFT -> Re{.}"""
    assert psd.size == N, "PSD et longueur temporelle doivent coïncider."
    white = np.random.randn(N)
    B = np.fft.fft(white)
    Bc = B * np.sqrt(psd)
    x = np.fft.ifft(Bc)
    return np.real(x)

def covariance_estimee(psd: np.ndarray, M: int = 400, eps_reg: float = 1e-6) -> np.ndarray:
    """
    Estimation brute de la covariance temporelle du bruit coloré
    par moyennage de M réalisations ; régularisation pour inversion stable.
    """
    N = psd.size
    C = np.zeros((N, N), dtype=float)
    for _ in range(M):
        x = generate_bruit_colore(N, psd)
        C += np.outer(x, x)
    C /= M
    C += eps_reg * np.eye(N)
    return C

# =========================
# --- Cas 1.1 : simple + bruit blanc
# =========================
# Paramètres 1.1
c = 3.0e8
Ge = Gr = sigma = 1.0
f = 2.0e7
w = 2.0e-7
Ae = 3.0e5
lam = c / f
Pe = Ae**2

# Grille temporelle et tirage distance
t = np.linspace(0.0, 3e-6, 1000)
tsamp = t[1] - t[0]
d = np.random.uniform(200.0, 400.0)

# Signal sans bruit + bruit blanc (std=1)
A_rec = get_amplitude(Pe, Ge, Gr, lam, sigma, d)
sig1 = get_received_pulse(d, t, f, w, A_rec)
noise1 = np.random.normal(0.0, 1.0, t.size)
data1 = sig1 + noise1

# Template amplitude 1
templ1 = get_template(1.0, f, w, tsamp)

# Sorties filtres
y1_custom = correlation_valid_maison(data1, templ1)
y1_scipy  = correlate(data1, templ1, mode='valid')

# =========================
# --- Cas 1.2 : signal complexe + bruit coloré
# =========================
td = np.linspace(0.0, 10.0, 1000)
ts = np.linspace(0.0, 1.0, 100)
dt_td = td[1] - td[0]
dt_ts = ts[1] - ts[0]
fd = np.fft.fftfreq(td.size, d=dt_td)
fs = np.fft.fftfreq(ts.size, d=dt_ts)

tau = 0.05
pulse1 = generate_pulse(250.0, tau, ts)
pulse2 = np.roll(generate_pulse(400.0, tau, ts), 60)
pulse3 = np.roll(generate_pulse(300.0, tau, ts), 75)
sig2 = pulse1 + pulse2 + pulse3                   # longueur 100 (fenêtre courte)

gamma = -1.2
PSD_d = generate_PSD_from_fftfreq(fd, gamma)      # pour td (N=1000)
PSD_s = generate_PSD_from_fftfreq(fs, gamma)      # pour ts (N=100)

bruit2 = generate_bruit_colore(td.size, PSD_d)    # trace longue bruit coloré
# injection à position aléatoire
rng = np.random.default_rng()
pos_idx = rng.integers(0, td.size - sig2.size)
data2 = bruit2.copy()
data2[pos_idx:pos_idx + sig2.size] += sig2

# Filtre adapté fg = C^{-1} s sur la fenêtre courte (N=100)
C = covariance_estimee(PSD_s, M=400, eps_reg=1e-6)
Cinv = np.linalg.inv(C)
fg = Cinv @ sig2

# Sorties filtres (même opération des deux côtés : matched filtering)
y2_custom = correlation_valid_maison(data2, fg)
y2_scipy  = correlate(data2, fg, mode='valid')

# =========================
# --- Comparaisons visuelles & numériques
# =========================
plt.figure(figsize=(10, 5))
plt.plot(y1_custom, label="Custom (1.1)")
plt.plot(y1_scipy, '--', label="SciPy correlate (1.1)")
plt.title("Comparaison corrélations – Cas 1.1")
plt.xlabel("Index (début de fenêtre)")
plt.ylabel("Sortie filtre")
plt.legend()
plt.tight_layout()
plt.savefig(outdir / "comparaison_corr_11.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(y2_custom, label="Custom (1.2, fg=C^-1 s)")
plt.plot(y2_scipy, '--', label="SciPy correlate (1.2, fg=C^-1 s)")
plt.title("Comparaison corrélations – Cas 1.2 (bruit coloré)")
plt.xlabel("Index (début de fenêtre)")
plt.ylabel("Sortie filtre")
plt.legend()
plt.tight_layout()
plt.savefig(outdir / "comparaison_corr_12.png", dpi=300, bbox_inches="tight")
plt.show()

# Écarts numériques
diff1 = np.max(np.abs(y1_custom - y1_scipy))
diff2 = np.max(np.abs(y2_custom - y2_scipy))
print(f"Max |diff| cas 1.1 = {diff1:.3e}")
print(f"Max |diff| cas 1.2 = {diff2:.3e}")

# =========================
# --- Temps d'exécution
# =========================
# On mesure séparément pour 1.1 et 1.2 sur une seule exécution (comparable à votre demande).
t0 = time(); _ = correlation_valid_maison(data1, templ1); t1 = time()
t_custom_11 = t1 - t0

t0 = time(); _ = correlate(data1, templ1, mode='valid'); t1 = time()
t_scipy_11 = t1 - t0

t0 = time(); _ = correlation_valid_maison(data2, fg); t1 = time()
t_custom_12 = t1 - t0

t0 = time(); _ = correlate(data2, fg, mode='valid'); t1 = time()
t_scipy_12 = t1 - t0

print(f"[1.1] Temps custom   : {t_custom_11:.6f} s | SciPy : {t_scipy_11:.6f} s")
print(f"[1.2] Temps custom   : {t_custom_12:.6f} s | SciPy : {t_scipy_12:.6f} s")

# =========================
# --- Emissions CO2 (codecarbon)
# =========================
# Pour obtenir un signal non-nul, on boucle 1000 fois (comme demandé)
# On mesure pour 1.1 (les tendances seront analogues pour 1.2)
tracker_custom = EmissionsTracker()
tracker_custom.start()
for _ in range(1000):
    correlation_valid_maison(data1, templ1)
tracker_custom.stop()
em_custom = getattr(tracker_custom, "final_emissions", 0.0)

tracker_scipy = EmissionsTracker()
tracker_scipy.start()
for _ in range(1000):
    correlate(data1, templ1, mode='valid')
tracker_scipy.stop()
em_scipy = getattr(tracker_scipy, "final_emissions", 0.0)

unit = "kg CO2eq"
if em_custom < 1e-6 and em_scipy < 1e-6:
    # Affichage aussi en microgrammes pour sensibilité
    print(f"Émissions custom (1000 itérations) : {em_custom*1e9:.3f} µg CO2eq ({em_custom:.3e} {unit})")
    print(f"Émissions SciPy (1000 itérations)  : {em_scipy*1e9:.3f} µg CO2eq ({em_scipy:.3e} {unit})")
else:
    print(f"Émissions custom (1000 itérations) : {em_custom:.6e} {unit}")
    print(f"Émissions SciPy (1000 itérations)  : {em_scipy:.6e} {unit}")

if not CODECARBON_OK:
    print(" codecarbon non installé ou indisponible : émissions affichées à 0 (fallback).")

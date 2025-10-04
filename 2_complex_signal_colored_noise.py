#!/usr/bin/env python
# coding: utf-8

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# --- Répertoire des figures
# =========================
outdir = Path("figures")
outdir.mkdir(exist_ok=True)

# =========================
# --- Paramètres de base ---
# =========================
td = np.linspace(0.0, 10.0, 1000)   # 1000 échantillons de 0 à 10 s
ts = np.linspace(0.0, 1.0, 100)     # 100 échantillons de 0 à 1 s
tau = 0.05                          # constante de temps (s)

dt_td = td[1] - td[0]
dt_ts = ts[1] - ts[0]

# Fréquences de Fourier correspondant aux grilles temporelles
fd = np.fft.fftfreq(len(td), d=dt_td)  # longueur 1000
fs = np.fft.fftfreq(len(ts), d=dt_ts)  # longueur 100

# =========================
# --- Fonctions utilitaires
# =========================

def generate_pulse(A: float, tau: float, t: np.ndarray) -> np.ndarray:
    """Pulse: montée linéaire de pente A puis décroissance exponentielle de cste tau."""
    return A * t * np.exp(-t / tau)

def generate_PSD_from_fftfreq(freqs: np.ndarray, gamma: float, f0: float = 10.0) -> np.ndarray:
    """
    Génère une PSD de bruit coloré de longueur N = len(freqs), compatible FFT,
    sous la forme: p = (|f|/f0)^gamma + 1.
    La case f=0 est définie proprement (on reprend la valeur de la première fréquence > 0).
    """
    N = freqs.size
    psd = (np.abs(freqs) / f0)**gamma + 1.0
    # Traiter f=0 (défini : remplace par la valeur à la première fréquence positive)
    if N > 1:
        # trouver l'indice de la première fréquence strictement positive
        pos_idx = np.argmax(freqs > 0)
        if freqs[pos_idx] > 0:
            psd[0] = psd[pos_idx]
    return psd

def generate_bruit_colore(N: int, psd: np.ndarray) -> np.ndarray:
    """
    Réalisation de bruit gaussien coloré de longueur N:
    FFT(bruit_blanc) * sqrt(PSD) -> IFFT -> partie réelle.
    """
    assert psd.size == N, "La PSD doit avoir la même longueur que le signal temporel."
    b_blanc = np.random.randn(N)
    B = np.fft.fft(b_blanc)
    Bc = B * np.sqrt(psd)
    b_colore = np.fft.ifft(Bc)
    return np.real(b_colore)

def covariance_estimee(psd: np.ndarray, M: int = 500, eps_reg: float = 1e-6) -> np.ndarray:
    """
    Estime la matrice de covariance temporelle du bruit coloré par moyennage d'échantillons.
    Ajoute une petite régularisation eps_reg * I pour garantir l'inversibilité.
    Note: approche brute O(N^2 M) – N=100 ici, ça passe.
    """
    N = psd.size
    C = np.zeros((N, N), dtype=float)
    for _ in range(M):
        x = generate_bruit_colore(N, psd)  # vecteur de taille N
        C += np.outer(x, x)
    C /= M
    C += eps_reg * np.eye(N)
    return C

def correlation_valid_maison(data: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """
    Corrélation croisée "valid" faite maison:
    out[i] = sum_{k=0..M-1} data[i+k] * filt[k]
    Longueur: N - M + 1
    """
    N = data.size
    M = filt.size
    if M > N:
        return np.array([], dtype=float)
    out = np.empty(N - M + 1, dtype=float)
    # boucle explicite
    for i in range(N - M + 1):
        out[i] = np.dot(data[i:i+M], filt)
    return out

# =========================
# --- Génération du signal
# =========================

# Trois pulses sur la fenêtre ts (N=100)
pulse1 = generate_pulse(250.0, tau, ts)                 # démarre à t=0
pulse2 = np.roll(generate_pulse(400.0, tau, ts), 60)    # +60 pas
pulse3 = np.roll(generate_pulse(300.0, tau, ts), 75)    # +75 pas

signal = pulse1 + pulse2 + pulse3   # longueur 100

# Tracé du signal sur ts
plt.figure()
plt.plot(ts, signal)
plt.title("Signal (somme de 3 pulses) sur ts")
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude (unité arbitraire)")
plt.savefig(outdir / "signal_ts.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# --- FFT du signal sur ts
# =========================
Signal_fft = np.fft.fft(signal)
plt.figure()
plt.stem(fs, np.real(Signal_fft))
plt.title("Partie réelle de FFT(signal) vs fs")
plt.xlabel("Fréquence (Hz)")
plt.ylabel("Re{FFT(signal)}")
plt.savefig(outdir / "fft_signal.png", dpi=300, bbox_inches="tight")
plt.show()

# Tracé des fréquences fs (pour observer la structure)
plt.figure()
plt.plot(fs, '.-')
plt.title("Structure de fs = fftfreq(N=100, dt)")
plt.xlabel("Index")
plt.ylabel("Fréquence (Hz)")
plt.savefig(outdir / "structure_fs.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# --- PSD et bruit coloré
# =========================
gamma = -1.2
PSD_d = generate_PSD_from_fftfreq(fd, gamma)   # pour la fenêtre td (N=1000)
PSD_s = generate_PSD_from_fftfreq(fs, gamma)   # pour la fenêtre ts (N=100)

# Tracé d'une PSD (sur |fs| triées pour visualisation plus lisible)
plt.figure()
order = np.argsort(np.abs(fs))
plt.plot(np.abs(fs)[order], PSD_s[order])
plt.title("PSD(|f|) sur la fenêtre ts")
plt.xlabel("|f| (Hz)")
plt.ylabel("PSD")
plt.savefig(outdir / "psd_ts.png", dpi=300, bbox_inches="tight")
plt.show()

# Réalisation de bruit coloré sur td (N=1000)
bruit_colore = generate_bruit_colore(len(td), PSD_d)

# =========================
# --- Données simulées d
# =========================
# Insère le signal (N=100) à une position aléatoire dans la trace longue (N=1000)
rng = np.random.default_rng()
position_index = rng.integers(0, len(td) - len(signal))
data = bruit_colore.copy()
data[position_index:position_index + len(signal)] += signal

# Visualisation rapide des données (une portion autour de l'insertion)
plt.figure()
start = max(0, position_index - 50)
stop  = min(len(td), position_index + len(signal) + 50)
plt.plot(td[start:stop], data[start:stop])
plt.title("Fenêtre des données autour de l'injection du signal")
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude")
plt.savefig(outdir / "data_injection.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# --- Filtre adapté fg = C^{-1} s
# =========================
# Covariance estimée sur la petite fenêtre (N=100) correspondant au modèle du signal
C = covariance_estimee(PSD_s, M=500, eps_reg=1e-6)
C_inv = np.linalg.inv(C)
fg = C_inv @ signal   # filtre adapté

# =========================
# --- Détection par filtrage adapté
# =========================
y_sig = correlation_valid_maison(data, fg)            # sortie filtre sur données
# Normalisation SNR : std de la sortie filtre appliquée au bruit seul
y_noise = correlation_valid_maison(bruit_colore, fg)
snr = y_sig / np.std(y_noise)

# Axe temps associé à la sortie "valid"
t_valid = td[:len(snr)]

# Détection (seuil 3)
idx_det = int(np.argmax(snr))
print("Index de détection :", idx_det, "| Index réel (début injection) :", position_index)

# Tracé du SNR
plt.figure()
plt.plot(t_valid, snr)
plt.axhline(3.0, linestyle='--', label='Seuil SNR=3')
plt.title("SNR après filtrage adapté (bruit coloré)")
plt.xlabel("Temps (s)")
plt.ylabel("SNR")
plt.legend()
plt.savefig(outdir / "snr_filtre.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# --- Étude de l’impact de γ sur le SNR
# =========================
gammas = [-0.5, -1.2, -2.0]
for gamma_test in gammas:
    PSD_d_test = generate_PSD_from_fftfreq(fd, gamma_test)
    bruit_colore_test = generate_bruit_colore(len(td), PSD_d_test)

    # Nouvelles données avec même signal et position aléatoire
    position_alea = rng.integers(0, len(td) - len(signal))
    data_test = bruit_colore_test.copy()
    data_test[position_alea:position_alea + len(signal)] += signal

    # Même filtre fg (on peut aussi régénérer C pour chaque gamma si on veut être “parfait”)
    y_sig_test = correlation_valid_maison(data_test, fg)
    y_noise_test = correlation_valid_maison(bruit_colore_test, fg)
    snr_test = y_sig_test / np.std(y_noise_test)

    plt.figure(figsize=(9, 4))
    plt.plot(td[:len(snr_test)], snr_test, label=f'γ = {gamma_test}')
    plt.axhline(3.0, linestyle='--')
    plt.xlabel("Temps (s)")
    plt.ylabel("SNR")
    plt.title("Impact de γ sur le SNR (filtre fixé)")
    plt.legend()
    plt.savefig(outdir / f"impact_gamma_{gamma_test}.png", dpi=300, bbox_inches="tight")
    plt.show()

# =========================
# --- Infos demandées
# =========================
print("Pas d'échantillonnage dt_ts =", dt_ts, "s | dt_td =", dt_td, "s")

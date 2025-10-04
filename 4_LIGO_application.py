#!/usr/bin/env python
# coding: utf-8

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from pycbc.catalog import Merger
from pycbc.filter import highpass, matched_filter
from pycbc.psd import interpolate
from pycbc.waveform import get_td_waveform

# =========================
# --- Répertoire des figures
# =========================
outdir = Path("figures")
outdir.mkdir(exist_ok=True)

# =========================
# 2.1 Accéder aux données LIGO
# =========================
m = Merger("GW150914")
strain = m.strain('H1')                 # TimeSeries (Hanford H1)
t = strain.sample_times                 # axe temps

# Données brutes
plt.figure(figsize=(10, 4))
plt.plot(t, strain, lw=0.8)
plt.xlabel("Temps (s)")
plt.ylabel("Strain")
plt.title("LIGO Hanford (H1) — données brutes (GW150914)")
plt.tight_layout()
plt.savefig(outdir / "ligo_h1_brut.png", dpi=300, bbox_inches="tight")
plt.close()

# Filtre passe-haut à 15 Hz
strain_hp = highpass(strain, 15.0)

# PSD via méthode Welch avec fenêtres de 4 s
psd = strain_hp.psd(4)                        # fréquence min ~ 0.25 Hz (1/4 s)
# Adapter la PSD à la résolution fréquentielle des données filtrées
psd = interpolate(psd, strain_hp.delta_f)

# Tracé PSD (log-log)
plt.figure(figsize=(8, 5))
plt.loglog(psd.sample_frequencies, psd, lw=1.0)
plt.xlabel("Fréquence (Hz)")
plt.ylabel("PSD (strain^2/Hz)")
plt.title("Densité spectrale de puissance (PSD) — Hanford (H1)")
plt.tight_layout()
plt.savefig(outdir / "ligo_h1_psd.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================
# 2.2 Générer un modèle avec PyCBC
# =========================
# Onde gravitationnelle (polarisation +) pour un binaire 50–50 M_sun, f_lower = 20 Hz
hp, hx = get_td_waveform(approximant="SEOBNRv4_opt",
                         mass1=50, mass2=50,
                         delta_t=strain_hp.delta_t,
                         f_lower=20.0)

# Ajuster la taille du modèle à celle des données
hp.resize(len(strain_hp))

# Tracer l'amplitude associée à la polarisation "+"
plt.figure(figsize=(10, 4))
plt.plot(hp.sample_times, hp, lw=0.8)
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude (arb.)")
plt.title("Modèle onde gravitationnelle (polarisation +) — 50-50 M$_\\odot$")
plt.tight_layout()
plt.savefig(outdir / "modele_hp_50_50.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================
# 2.3 Filtrage adapté & SNR
# =========================
snr = matched_filter(hp, strain_hp, psd=psd, low_frequency_cutoff=20.0)
snr = snr.crop(8, 8)  # enlever les artefacts de bord

# Tracé SNR
plt.figure(figsize=(10, 4))
plt.plot(snr.sample_times, abs(snr), lw=1.0, label="|SNR|")
plt.xlabel("Temps (s)")
plt.ylabel("SNR")
plt.title("SNR (filtrage adapté) — GW150914 (H1)")
plt.legend()
plt.tight_layout()
plt.savefig(outdir / "snr_filtrage_h1.png", dpi=300, bbox_inches="tight")
plt.close()

# SNR max (méthode PyCBC + index via NumPy)
snr_abs = abs(snr)                         # TimeSeries PyCBC
snr_abs_arr = np.array(snr_abs)            # ndarray pour l’index
idx_max = int(np.argmax(snr_abs_arr))      # index du max
snr_max_val = float(snr_abs_arr[idx_max])  # valeur max
snr_max_t   = float(snr.sample_times[idx_max])
print(f"SNR max = {snr_max_val:.2f} à t = {snr_max_t:.3f} s")

# =========================
# Balayage des masses (égales) 10 → 50 M_sun par pas de 5
# =========================
masses = list(range(10, 55, 5))
snr_peaks = []

for m_equal in masses:
    htmp, _ = get_td_waveform(approximant="SEOBNRv4_opt",
                              mass1=m_equal, mass2=m_equal,
                              delta_t=strain_hp.delta_t,
                              f_lower=20.0)
    htmp.resize(len(strain_hp))
    snr_tmp = matched_filter(htmp, strain_hp, psd=psd, low_frequency_cutoff=20.0)
    snr_tmp = snr_tmp.crop(8, 8)
    # idem: passer par NumPy pour le max
    snr_peaks.append(float(np.array(abs(snr_tmp)).max()))

best_idx = int(np.argmax(snr_peaks))
best_mass = masses[best_idx]
best_snr  = snr_peaks[best_idx]
print(f"Masse optimale (m1=m2) ≈ {best_mass} M_sun avec SNR max ≈ {best_snr:.2f}")

# Courbe SNR max vs masse
plt.figure(figsize=(8, 4))
plt.plot(masses, snr_peaks, marker='o')
plt.xlabel("Masse (m1 = m2) [M$_\\odot$]")
plt.ylabel("SNR max")
plt.title("Optimisation de la masse par filtrage adapté (H1)")
plt.tight_layout()
plt.savefig(outdir / "snr_max_vs_masse.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================
# Comparaison aux résultats publiés (LIGO, GW150914)
# =========================
print("\nComparaison aux masses LIGO (GW150914) :")
print("• LIGO/PRL (2016) : m1 ≈ 36 M_sun, m2 ≈ 29 M_sun ; BH final ≈ 62 M_sun.")

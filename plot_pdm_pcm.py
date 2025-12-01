# plot_pdm_pcm.py
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

from pdm_to_pcm import (
    unpack_pdm_bits,
)

PDM_FILE = "mic0_all_zeros.pdm"     # your raw PDM capture
FS_PDM = 3_072_000                  # PDM bit rate
DECIM = 16                          # 3.072 MHz / 16 = 192 kHz
PASSBAND = 20_000                   # desired audio band (20 kHz)
NUMTAPS = 255


def main():

    # ---------------------------------------------------------
    # 0) Load raw PDM
    # ---------------------------------------------------------
    if not os.path.exists(PDM_FILE):
        print(f"File not found: {PDM_FILE}")
        return

    with open(PDM_FILE, "rb") as f:
        raw = f.read()

    # ---------------------------------------------------------
    # 1) UNPACK PDM BITS
    # ---------------------------------------------------------
    pdm = unpack_pdm_bits(raw, bitorder="msb", byte_reverse=False)
    t_pdm = np.arange(len(pdm)) / FS_PDM

    plt.figure(figsize=(10, 3))
    plt.title("Raw PDM bits (first 200 samples)")
    plt.step(t_pdm[:200], pdm[:200], where='post', linewidth=0.7)
    plt.xlabel("Time [s]")
    plt.ylabel("±1")
    plt.ylim([-1.5, 1.5])

    # ---------------------------------------------------------
    # 2) FIR FILTER AT PDM RATE
    # ---------------------------------------------------------
    # Design low-pass at PDM rate, with PASSBAND up to 20 kHz
    cutoff = PASSBAND / (FS_PDM / 2.0)   # normalized cutoff (0–1)
    fir = signal.firwin(numtaps=NUMTAPS, cutoff=cutoff)

    # --- NEW: Plot FIR frequency response ---
    w, h = signal.freqz(fir, worN=4096, fs=FS_PDM)
    fs_pcm = FS_PDM // DECIM

    plt.figure(figsize=(10, 4))
    plt.title("FIR Low-pass Frequency Response")
    # magnitude in dB, avoid log(0)
    mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
    plt.plot(w, mag_db, linewidth=0.8)
    plt.axvline(PASSBAND, color='k', linestyle='--', linewidth=0.7,
                label="Passband edge")
    plt.axvline(fs_pcm / 2, color='r', linestyle='--', linewidth=0.7,
                label="New Nyquist (fs_pcm/2)")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.grid(True, which="both", linestyle=":")
    plt.legend(loc="best")

    # --- Apply filter to the PDM stream ---
    y = signal.lfilter(fir, 1.0, pdm)
    t_pdm_lp = t_pdm

    plt.figure(figsize=(10, 3))
    plt.title("After FIR low-pass (first 2000 samples, still at PDM rate)")
    plt.plot(t_pdm_lp[:2000], y[:2000], linewidth=0.7)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")

    # ---------------------------------------------------------
    # 3) DECIMATION
    # ---------------------------------------------------------
    pcm_raw = y[::DECIM]
    # fs_pcm already computed above
    t_pcm = np.arange(len(pcm_raw)) / fs_pcm

    samples_to_show = int(fs_pcm * 0.01)   # 10 ms
    plt.figure(figsize=(10, 3))
    plt.title(f"After Decimation (fs = {fs_pcm} Hz) — First 10 ms")
    plt.plot(t_pcm[:samples_to_show], pcm_raw[:samples_to_show], linewidth=0.7)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")

    # ---------------------------------------------------------
    # 4) DC REMOVAL
    # ---------------------------------------------------------
    pcm_dc = pcm_raw - np.mean(pcm_raw)

    plt.figure(figsize=(10, 3))
    plt.title("After DC Removal (First 10 ms)")
    plt.plot(t_pcm[:samples_to_show], pcm_dc[:samples_to_show], linewidth=0.7)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")

    # ---------------------------------------------------------
    # 5) NORMALIZATION (int16 PCM)
    # ---------------------------------------------------------
    peak = np.max(np.abs(pcm_dc)) + 1e-12
    pcm_norm = (pcm_dc / peak) * 32767.0
    pcm_i16 = pcm_norm.astype(np.int16)

    plt.figure(figsize=(10, 3))
    plt.title("Final Normalized PCM (First 10 ms)")
    plt.plot(
        t_pcm[:samples_to_show],
        pcm_norm[:samples_to_show] / 32768.0,
        linewidth=0.7
    )
    plt.xlabel("Time [s]")
    plt.ylabel("Normalized amplitude")

    # ---------------------------------------------------------
    # 6) SPECTROGRAM
    # ---------------------------------------------------------
    plt.figure(figsize=(10, 4))
    plt.title("Final PCM Spectrogram")
    plt.specgram(
        pcm_norm.astype(np.float32) / 32768.0,
        Fs=fs_pcm,
        NFFT=1024,
        noverlap=512
    )
    plt.xlabel("Time [s]")
    plt.ylabel("Frequency [Hz]")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

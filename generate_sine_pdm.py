import numpy as np
import matplotlib.pyplot as plt

from new_pdm_to_pcm import pdm_to_pcm_multistage

# ---------------------------------------------
# 1. Parameters
# ---------------------------------------------
fs_pcm = 48_000           # target PCM sample rate after decimation
freq = 1000               # 1 kHz sine
duration = 0.02           # 20 ms
fs_pdm = 3_072_000        # raw PDM bit rate (must match decimator)
decim_total = fs_pdm // fs_pcm   # should be exactly 64

assert decim_total == 64, "Expected fs_pdm / fs_pcm to be 64"

# ---------------------------------------------
# 2. Generate clean PCM sine wave
# ---------------------------------------------
t_pcm = np.arange(int(duration * fs_pcm)) / fs_pcm
sine_pcm = np.sin(2 * np.pi * freq * t_pcm)

# ---------------------------------------------
# 3. Convert PCM sine → PDM (fake)
#     Using simple 1-bit sign modulation (NOT sigma-delta)
# ---------------------------------------------
# Upsample PCM to PDM rate
sine_pcm_upsampled = np.repeat(sine_pcm, decim_total)

# Convert sine → bits (1 for positive, 0 for negative)
pdm_bits = (sine_pcm_upsampled > 0).astype(np.uint8)

# Pack 8 bits per byte
pdm_bytes = np.packbits(pdm_bits, bitorder="big").tobytes()

print(f"Generated fake PDM bytes: {len(pdm_bytes)}")

# ---------------------------------------------
# 4. Run YOUR PDM → PCM conversion pipeline
#     (multistage: ÷8 → ÷4 → ÷2)
# ---------------------------------------------
pcm_out, fs_out = pdm_to_pcm_multistage(pdm_bytes, fs_pdm=fs_pdm)

print(f"Output PCM sample rate: {fs_out} Hz")
print(f"PCM length: {len(pcm_out)} samples")

# Normalize to [-1,1] for plotting
pcm_out_norm = pcm_out.astype(np.float32) / 32768.0

# ---------------------------------------------
# 5. Plot: original sine vs reconstructed sine
# ---------------------------------------------
N_show = 1000  # show first few samples

plt.figure(figsize=(12,4))
plt.plot(t_pcm[:N_show], sine_pcm[:N_show], label="Original PCM Sine")
plt.plot(t_pcm[:N_show], pcm_out_norm[:N_show], label="Reconstructed PCM", alpha=0.7)
plt.title("PDM→PCM Validation using 1 kHz Sine")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------------------------
# 6. FFT check (should show a strong peak at 1 kHz)
# ---------------------------------------------
fft = np.fft.rfft(pcm_out_norm)
freqs = np.fft.rfftfreq(len(pcm_out_norm), 1/fs_out)

plt.figure(figsize=(10,4))
plt.plot(freqs, np.abs(fft))
plt.title("Reconstructed PCM FFT")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, 5000)  # look in 0-5 kHz range
plt.grid(True)
plt.tight_layout()
plt.show()

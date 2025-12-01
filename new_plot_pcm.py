# new_plot_pcm.py
import numpy as np
import matplotlib.pyplot as plt

from new_pdm_to_pcm import convert_hex_file_to_pcm

# Path to the MCU hex-text capture
HEX_FILE = "output_hex.txt"   # change if your file is named differently

# How much audio to show (seconds)
DURATION_TO_SHOW = 0.01       # 10 ms


def main():
    # 1) Convert the hex capture to PCM for each mic
    pcm_by_ch, fs_pcm = convert_hex_file_to_pcm(HEX_FILE, expected_channels=5)

    if not pcm_by_ch:
        print("No channels found in file.")
        return

    channels = sorted(pcm_by_ch.keys())
    print(f"Found channels: {channels}")
    print(f"PCM sample rate: {fs_pcm} Hz")

    # 2) Make all channels the same length (truncate to shortest)
    min_len = min(len(pcm_by_ch[ch]) for ch in channels)
    samples_to_show = min(int(fs_pcm * DURATION_TO_SHOW), min_len)

    t = np.arange(samples_to_show) / fs_pcm

    # 3) Plot all microphones on one figure
    plt.figure(figsize=(12, 4))
    for ch in channels:
        # convert int16 back to [-1,1] for plotting
        pcm_norm = pcm_by_ch[ch][:samples_to_show].astype(np.float32) / 32768.0
        plt.plot(t, pcm_norm, label=f"Mic {ch}", linewidth=0.8)

    plt.title(f"Final Normalized PCM — All Microphones (First {DURATION_TO_SHOW*1000:.1f} ms)")
    plt.xlabel("Time [s]")
    plt.ylabel("Normalized Amplitude")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

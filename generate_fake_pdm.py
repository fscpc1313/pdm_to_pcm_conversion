# generate_fake_pdm.py
import numpy as np

def generate_constant_pdm(bit_value: int, length_bits: int = 100_000) -> bytes:
    assert bit_value in (0, 1)

    bits = np.full(length_bits, bit_value, dtype=np.uint8)

    # NumPy wants bitorder='big' or 'little'
    packed = np.packbits(bits, bitorder="big")

    return packed.tobytes()


def generate_sine_pdm(
    freq=1000,
    duration=0.01,
    fs_pdm=3_072_000,
    amplitude=0.8
):
    t = np.arange(int(duration * fs_pdm)) / fs_pdm
    sine = amplitude * np.sin(2 * np.pi * freq * t)

    # Fake PDM: 1 = positive, 0 = negative
    bits = (sine > 0).astype(np.uint8)

    packed = np.packbits(bits, bitorder="big")
    return packed.tobytes()


def save_pdm(path: str, pdm_bytes: bytes):
    with open(path, "wb") as f:
        f.write(pdm_bytes)


def main():
    pdm_ones = generate_constant_pdm(1, length_bits=200_000)
    save_pdm("mic0_all_ones.pdm", pdm_ones)

    pdm_zeros = generate_constant_pdm(0, length_bits=200_000)
    save_pdm("mic0_all_zeros.pdm", pdm_zeros)

    pdm_sine = generate_sine_pdm(freq=1000, duration=0.01)
    save_pdm("mic0.pdm", pdm_sine)

    print("Generated:")
    print("  mic0_all_ones.pdm")
    print("  mic0_all_zeros.pdm")
    print("  mic0.pdm")

if __name__ == "__main__":
    main()

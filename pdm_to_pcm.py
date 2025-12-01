# pdm_to_pcm.py
import os
import numpy as np
from scipy import signal
import wave

# --------- utilities ---------
# Some MCUs pack bits MSB-first (common). If your audio sounds inverted or DC-biased,
# try bitorder='lsb' or enable byte-wise bit-reversal.
def unpack_pdm_bits(pdm_bytes: bytes, bitorder: str = "msb", byte_reverse: bool = False) -> np.ndarray:
    b = np.frombuffer(pdm_bytes, dtype=np.uint8)

    if byte_reverse:
        # reverse bit-order in each byte via a 256-entry LUT
        lut = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8)
        b = lut[b]

    # Map our legacy names to NumPy's expected strings
    if bitorder in ("msb", "big"):
        np_bitorder = "big"
    elif bitorder in ("lsb", "little"):
        np_bitorder = "little"
    else:
        raise ValueError(f"Unknown bitorder: {bitorder}")

    bits = np.unpackbits(b, bitorder=np_bitorder)  # 0/1 at 3.072 MHz
    # Map {0,1} → {-1,+1} (zero-mean density)
    return bits.astype(np.float32) * 2.0 - 1.0


def save_wav(path: str, pcm_i16: np.ndarray, fs: int) -> None:
    pcm_i16 = np.asarray(pcm_i16, dtype=np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(pcm_i16.tobytes())

# --------- Pipeline A: single-stage FIR → ÷64 ---------
def pdm_to_pcm_single_stage(
    pdm_bytes: bytes,
    fs_pdm: int = 3_072_000,
    decim: int = 16,
    passband_hz: float = 20_000.0,
    numtaps: int = 255,
    bitorder: str = "msb",
    byte_reverse: bool = False,
):
    """
    Simple & solid: FIR low-pass at PDM rate, then pick every 64th sample.
    3.072 MHz / 16 → 192 kHz.
    """
    pdm = unpack_pdm_bits(pdm_bytes, bitorder=bitorder, byte_reverse=byte_reverse)

    # FIR design at the PDM rate (Hamming window)
    cutoff = passband_hz / (fs_pdm / 2.0)  # normalize to Nyquist
    fir = signal.firwin(numtaps=numtaps, cutoff=cutoff)  # linear phase

    # Filter then decimate
    y = signal.lfilter(fir, 1.0, pdm)
    pcm = y[::decim]

    # DC remove (optional but often helpful)
    pcm = pcm - np.mean(pcm)

    # Normalize & convert
    peak = np.max(np.abs(pcm)) + 1e-12
    pcm = (pcm / peak) * 32767.0
    pcm_i16 = pcm.astype(np.int16)
    return pcm_i16, fs_pdm // decim

# --------- Pipeline B: multistage 8 × 4 × 2 ---------
def pdm_to_pcm_multistage(
    pdm_bytes: bytes,
    fs_pdm: int = 3_072_000,
    bitorder: str = "msb",
    byte_reverse: bool = False,
    remove_dc: bool = True,
):
    """
    Efficient & clean spectrum:
      Stage 1: decimate by 8  (3.072 MHz → 384 kHz)
      Stage 2: decimate by 4  (384 kHz  → 96 kHz)
      Stage 3: decimate by 2  (96 kHz   → 48 kHz)
    SciPy uses good FIR anti-aliasing filters internally for decimate(ftype='fir').
    """
    x = unpack_pdm_bits(pdm_bytes, bitorder=bitorder, byte_reverse=byte_reverse)

    # Keep causal filters (zero_phase=False) so this also works on streaming chunks
    x = signal.decimate(x, 8,   ftype="fir", zero_phase=False)
    x = signal.decimate(x, 4,   ftype="fir", zero_phase=False)
    x = signal.decimate(x, 2,   ftype="fir", zero_phase=False)

    if remove_dc:
        x = x - np.mean(x)

    # Normalize & convert
    peak = np.max(np.abs(x)) + 1e-12
    x = (x / peak) * 32767.0
    pcm_i16 = x.astype(np.int16)
    return pcm_i16, fs_pdm // 16


# --------- (Optional) streaming helpers ---------
class PDMToPCMStreamSingleStage:
    """
    Streaming version for continuous USB reads.
    Maintain FIR state (zi) and return PCM per chunk.
    """
    def __init__(self, fs_pdm=3_072_000, decim=16, passband_hz=20_000.0, numtaps=255, bitorder="msb", byte_reverse=False):
        self.fs_pdm = fs_pdm; self.decim = decim; self.bitorder = bitorder; self.byte_reverse = byte_reverse
        cutoff = passband_hz / (fs_pdm / 2.0)
        self.fir = signal.firwin(numtaps=numtaps, cutoff=cutoff)
        self.zi = signal.lfilter_zi(self.fir, 1.0)
        self._carry = 0  # to keep exact decimation alignment across chunks

    def process(self, pdm_bytes: bytes):
        pdm = unpack_pdm_bits(pdm_bytes, self.bitorder, self.byte_reverse)
        y, self.zi = signal.lfilter(self.fir, 1.0, pdm, zi=self.zi)
        # Decimate with preserved phase across calls
        start = self._carry
        pcm = y[start::self.decim]
        self._carry = (start - (len(pdm) % self.decim)) % self.decim
        pcm = pcm - np.mean(pcm)
        peak = np.max(np.abs(pcm)) + 1e-12
        return (pcm / peak * 32767.0).astype(np.int16), self.fs_pdm // self.decim
    
   



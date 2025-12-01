# new_pdm_to_pcm.py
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


# --------- Pipeline A: single-stage FIR → ÷decim ---------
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
    Simple & solid: FIR low-pass at PDM rate, then pick every Nth sample.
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
        self.fs_pdm = fs_pdm
        self.decim = decim
        self.bitorder = bitorder
        self.byte_reverse = byte_reverse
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


# ------------------------------------------------------------------
# NEW: helpers for MCU hex-text capture format
# Each packet in the hex stream:
#   byte 1: 0xFF
#   byte 2: 0xFF
#   byte 3: channel number (0-4)
#   byte 4-5: number of data bytes in packet (little endian)
#   then: that many data bytes (PDM)
# ------------------------------------------------------------------

def parse_pdm_hex_capture_stream(path: str, expected_channels: int = 5):
    """
    Parse a hex-text file that contains many packets concatenated, e.g.:

        ffff000400....ffff010400....

    We:
      - read the whole file
      - scan for 5-byte headers 0xFF 0xFF ch lenL lenH
      - append data bytes to mic_buffers[ch]
    """
    # Read whole file as one long hex string, strip whitespace/newlines
    with open(path, "r") as f:
        s = "".join(line.strip() for line in f if line.strip())

    # Remove any stray whitespace just in case
    s = "".join(ch for ch in s if not ch.isspace())

    mic_buffers = {ch: bytearray() for ch in range(expected_channels)}

    idx = 0
    n = len(s)

    while idx + 10 <= n:
        # 5-byte header = 10 hex chars
        header_hex = s[idx:idx + 10]
        try:
            header = bytes.fromhex(header_hex)
        except ValueError:
            # Not valid hex at this position; move forward a nibble and keep scanning
            idx += 2
            continue

        if len(header) != 5 or header[0] != 0xFF or header[1] != 0xFF:
            # Not a valid sync header; move forward a byte (2 hex chars)
            idx += 2
            continue

        ch = header[2]
        if ch >= expected_channels:
            # Unknown channel; skip this header and continue
            idx += 10
            continue

        # Length is LITTLE-endian: len = header[3] + 256*header[4]
        length_le = header[3] | (header[4] << 8)
        data_hex_len = length_le * 2

        idx += 10  # move past header
        if idx + data_hex_len > n:
            # Incomplete final packet; stop parsing
            break

        data_hex = s[idx:idx + data_hex_len]
        try:
            data_bytes = bytes.fromhex(data_hex)
        except ValueError:
            # Corrupted data region; move a bit forward and continue
            idx += 2
            continue

        mic_buffers[ch].extend(data_bytes)
        idx += data_hex_len

    # Return only channels that got some data
    return {ch: bytes(buf) for ch, buf in mic_buffers.items() if len(buf) > 0}


def convert_hex_file_to_pcm(
    hex_path: str,
    fs_pdm: int = 3_072_000,
    bitorder: str = "msb",
    byte_reverse: bool = False,
    remove_dc: bool = True,
    expected_channels: int = 5,
):
    """
    1) parse the MCU hex-text capture
    2) run pdm_to_pcm_multistage per channel

    Returns:
        pcm_by_channel: dict {channel: int16 PCM array}
        fs_pcm:         output PCM sample rate (same for all channels)
    """
    pdm_by_channel = parse_pdm_hex_capture_stream(hex_path, expected_channels)

    pcm_by_channel = {}
    fs_pcm = None

    for ch, pdm_bytes in pdm_by_channel.items():
        if not pdm_bytes:
            continue

        pcm_i16, fs_local = pdm_to_pcm_multistage(
            pdm_bytes,
            fs_pdm=fs_pdm,
            bitorder=bitorder,
            byte_reverse=byte_reverse,
            remove_dc=remove_dc,
        )

        pcm_by_channel[ch] = pcm_i16
        if fs_pcm is None:
            fs_pcm = fs_local

    return pcm_by_channel, fs_pcm

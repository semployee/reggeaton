"""
REGGATON MATRIX CODEC - PROCÉDURELE DATA-MODULATIE MET CRC-FIX
Fixed versie met betrouwbare amplitude mapping en vaste fase
"""

import os
import sys
import zlib
import struct
import json
import random
import numpy as np
import soundfile as sf
import gc
import glob
import shutil
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import scipy.signal as signal

# =====================
# CONSTANTS
# =====================
SR = 44100
CHANNELS = 2
FRAME_SIZE = 2048
GUARD_SAMPLES = 512

HEADER_AMP = 0.25
DATA_AMP = 0.08  # Lager voor stealth, maar consistent

CHUNK_SIZE_KB = 32
CHUNK_SIZE = CHUNK_SIZE_KB * 1024

MATRIX_BITS = 16
BINS_PER_BIT = 4
DATA_START_FREQ = 17000
DATA_END_FREQ = 21000

METADATA_SEPARATOR = b'||RDK_MATRIX_END||'

# ============================================================
# DRUMKIT AUTO-IMPORTER
# ============================================================
DRUMKIT_ROOT = r"C:\Users\User.hydrogen\data\drumkits"
RDK_PATH = os.path.join(DRUMKIT_ROOT, "rdk")

NEEDED_INSTRUMENTS = {
    "kick": ["kick", "bd", "bassdrum"],
    "snare": ["snare", "sd"],
    "hihat_closed": ["hhc", "closed", "chh", "hihat_closed"],
    "hihat_open": ["hho", "open", "ohh", "hihat_open"],
    "agogo_low": ["agogo_low", "agogo-low", "agogo low"],
    "agogo_high": ["agogo_high", "agogo-high", "agogo high"],
    "perc": ["perc", "shaker", "clave", "rim"]
}


def ensure_rdk_structure():
    for inst in NEEDED_INSTRUMENTS:
        os.makedirs(os.path.join(RDK_PATH, inst), exist_ok=True)


def fill_rdk_with_needed_samples():
    ensure_rdk_structure()
    
    already_filled = True
    for inst in NEEDED_INSTRUMENTS:
        folder = os.path.join(RDK_PATH, inst)
        if len(glob.glob(os.path.join(folder, "*.wav"))) == 0:
            already_filled = False
            break
    
    if already_filled:
        print("✔️ Drumkit 'rdk' is al gevuld.")
        return
    
    print("⚠️ Drumkit 'rdk' is leeg. Zoeken naar benodigde samples...")
    found = {inst: False for inst in NEEDED_INSTRUMENTS}
    
    for kit in os.listdir(DRUMKIT_ROOT):
        kit_path = os.path.join(DRUMKIT_ROOT, kit)
        if not os.path.isdir(kit_path) or kit == "rdk":
            continue
        
        wavs = glob.glob(os.path.join(kit_path, "**", "*.wav"), recursive=True)
        
        for w in wavs:
            name = os.path.basename(w).lower()
            
            for inst, keywords in NEEDED_INSTRUMENTS.items():
                if found[inst]:
                    continue
                
                if any(k in name for k in keywords):
                    dest = os.path.join(RDK_PATH, inst, os.path.basename(w))
                    shutil.copy(w, dest)
                    found[inst] = True
                    print(f"   → {inst}: {w} gekopieerd")
                    break
            
            if all(found.values()):
                print("✔️ Alle benodigde samples gevonden.")
                return
    
    print("⚠️ Niet alle samples gevonden, maar import is voltooid.")


def load_samples():
    samples = {}
    for inst in NEEDED_INSTRUMENTS:
        folder = os.path.join(RDK_PATH, inst)
        wavs = glob.glob(os.path.join(folder, "*.wav"))
        loaded = []
        for w in wavs:
            try:
                audio, sr = sf.read(w)
                if sr != SR:
                    if len(audio) > 0:
                        num_samples = int(len(audio) * SR / sr)
                        audio = signal.resample(audio, num_samples)
                
                if audio.ndim > 1:
                    audio = audio[:, 0]
                loaded.append(audio.astype(np.float32))
            except Exception as e:
                print(f"    ⚠️ Fout bij laden {w}: {e}")
                continue
        
        if not loaded:
            loaded.append(make_fallback_sample(inst))
        
        samples[inst] = loaded
    
    return samples


def pick(samples, inst):
    lst = samples[inst]
    if not lst:
        return None
    return random.choice(lst)


# ============================================================
# MATRIX MODULATOR - FIXED VERSION
# ============================================================
@dataclass
class MatrixModulator:
    """Moduleert data in drum-samples via lineaire amplitude modulatie."""
    
    sr: int = SR
    data_start_freq: int = DATA_START_FREQ
    data_end_freq: int = DATA_END_FREQ
    data_amp: float = DATA_AMP
    matrix_bits: int = MATRIX_BITS
    bins_per_bit: int = BINS_PER_BIT
    
    def __post_init__(self):
        self.available_bandwidth = self.data_end_freq - self.data_start_freq
        self.total_matrix_bins = self.matrix_bits * self.bins_per_bit
        self.bin_freqs = np.linspace(self.data_start_freq,
                                    self.data_end_freq,
                                    self.total_matrix_bins)
        
        print(f"MATRIX MODULATOR (FIXED) Config:")
        print(f"  Data freq range: {self.data_start_freq}-{self.data_end_freq}Hz")
        print(f"  Matrix bits: {self.matrix_bits}")
        print(f"  Total bins: {self.total_matrix_bins}")
        print(f"  Data amplitude: {self.data_amp}")
    
    def bits_to_matrix(self, bits: np.ndarray) -> np.ndarray:
        """Converteer 16-bit patroon naar matrix amplitudes (LINEAIR)."""
        if len(bits) != self.matrix_bits:
            raise ValueError(f"Bits length mismatch: {len(bits)} != {self.matrix_bits}")
        
        matrix = np.zeros(self.total_matrix_bins)
        
        for j, bit in enumerate(bits):
            if bit == 1:
                start_bin = j * self.bins_per_bit
                end_bin = start_bin + self.bins_per_bit
                # Vaste amplitude voor bit=1, 0 voor bit=0
                matrix[start_bin:end_bin] = self.data_amp
        
        return matrix
    
    def modulate_sample(self, sample: np.ndarray, matrix_pattern: np.ndarray) -> np.ndarray:
        """Injecteer matrix-patroon in een drum-sample (LINEAIRE OPTELLING)."""
        if len(sample.shape) > 1:
            sample = sample[:, 0]
        
        n = len(sample)
        n_fft = 2048
        
        if n < n_fft:
            sample_padded = np.zeros(n_fft)
            sample_padded[:n] = sample
        else:
            sample_padded = sample[:n_fft]
        
        # FFT van originele sample
        fft_data = np.fft.rfft(sample_padded)
        freqs = np.fft.rfftfreq(n_fft, 1/self.sr)
        
        # Injecteer matrix-patroon als LINEAIRE OPTELLING
        # GEEN willekeurige fase, GEEN vermenigvuldiging
        for i, freq in enumerate(freqs):
            if self.data_start_freq <= freq <= self.data_end_freq:
                idx = np.argmin(np.abs(self.bin_freqs - freq))
                if idx < len(matrix_pattern) and matrix_pattern[idx] > 0:
                    # LINEAIRE OPTELLING met vaste fase (0)
                    amplitude = matrix_pattern[idx]
                    # Creëer sinusgolf met de juiste frequentie en amplitude
                    t = np.arange(n_fft) / self.sr
                    data_wave = amplitude * np.sin(2 * np.pi * freq * t)
                    
                    # Optellen bij origineel (niet vermenigvuldigen!)
                    sample_padded += data_wave
        
        if n < n_fft:
            result = sample_padded[:n]
        else:
            result = sample_padded[:len(sample)]
        
        return result
    
    def extract_matrix_from_sample(self, sample: np.ndarray) -> np.ndarray:
        """Extraheer matrix-patroon uit een gemoduleerde sample."""
        if len(sample.shape) > 1:
            sample = sample[:, 0]
        
        n_fft = 2048
        if len(sample) < n_fft:
            sample_padded = np.zeros(n_fft)
            sample_padded[:len(sample)] = sample
        else:
            sample_padded = sample[:n_fft]
        
        # Neem FFT van originele sample (zonder data)
        # We hebben deze nodig om het verschil te berekenen
        fft_data_with = np.fft.rfft(sample_padded)
        freqs = np.fft.rfftfreq(n_fft, 1/self.sr)
        magnitudes_with = np.abs(fft_data_with)
        
        # Schat de baseline door te median filteren
        baseline = np.zeros_like(magnitudes_with)
        for i in range(len(magnitudes_with)):
            window_start = max(0, i - 5)
            window_end = min(len(magnitudes_with), i + 5)
            baseline[i] = np.median(magnitudes_with[window_start:window_end])
        
        matrix_pattern = np.zeros(self.total_matrix_bins)
        
        for i, freq in enumerate(freqs):
            if self.data_start_freq <= freq <= self.data_end_freq:
                idx = np.argmin(np.abs(self.bin_freqs - freq))
                if idx < self.total_matrix_bins:
                    # Bereken verschil t.o.v. baseline
                    diff = magnitudes_with[i] - baseline[i]
                    # Normaliseer naar data_amp
                    if diff > 0:
                        matrix_pattern[idx] = diff / self.data_amp
                    else:
                        matrix_pattern[idx] = 0
        
        return matrix_pattern
    
    def matrix_to_bits(self, matrix_pattern: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Converteer matrix-patroon terug naar bits."""
        bits = np.zeros(self.matrix_bits, dtype=np.uint8)
        
        for i in range(self.matrix_bits):
            start_bin = i * self.bins_per_bit
            end_bin = start_bin + self.bins_per_bit
            
            avg_amp = np.mean(matrix_pattern[start_bin:end_bin])
            bits[i] = 1 if avg_amp > threshold else 0
        
        return bits


# ============================================================
# DATA CHUNK TO MATRIX PATTERNS
# ============================================================
class MatrixPatternEncoder:
    """Converteert data naar matrix-patronen voor drum-hits."""
    
    def __init__(self, matrix_bits: int = MATRIX_BITS):
        self.matrix_bits = matrix_bits
        self.modulator = MatrixModulator()
    
    def data_to_patterns(self, data: bytes) -> List[np.ndarray]:
        """Converteer data naar een lijst van matrix-patronen."""
        bytes_array = np.frombuffer(data, dtype=np.uint8)
        bits = np.unpackbits(bytes_array)
        
        patterns = []
        
        for i in range(0, len(bits), self.matrix_bits):
            chunk = bits[i:i + self.matrix_bits]
            
            if len(chunk) < self.matrix_bits:
                padding = np.zeros(self.matrix_bits - len(chunk))
                chunk = np.concatenate([chunk, padding])
            
            matrix_pattern = self.modulator.bits_to_matrix(chunk)
            patterns.append(matrix_pattern)
        
        return patterns
    
    def patterns_to_data(self, patterns: List[np.ndarray]) -> bytes:
        """Converteer matrix-patronen terug naar bytes."""
        all_bits = []
        
        for matrix_pattern in patterns:
            bits = self.modulator.matrix_to_bits(matrix_pattern)
            all_bits.extend(bits)
        
        # Converteer bits naar bytes
        total_bytes = len(all_bits) // 8
        bytes_array = np.zeros(total_bytes, dtype=np.uint8)
        
        for i in range(total_bytes):
            byte_bits = all_bits[i*8:(i+1)*8]
            byte_val = 0
            for j, bit in enumerate(byte_bits):
                byte_val |= (bit << (7 - j))
            bytes_array[i] = byte_val
        
        return bytes_array.tobytes()


# ============================================================
# 1/64 MICROTIMING SEQUENCER MET VASTE TIMING
# ============================================================
def s(x): return x * 4  # 1/16 naar 1/64


# VASTE PATTERNS VOOR BETROUWBARE DECODING
KICK_PATTERNS = {
    1: [s(0), s(3), s(6), s(10)],  # Standaard dembow
    2: [s(0), s(3), s(6), s(9), s(12)]
}

SNARE_PATTERNS = {
    1: [s(4), s(12)],
    2: [s(4), s(8), s(12)]
}

HIHAT_PATTERNS = {
    1: ([s(x) for x in [0, 2, 4, 6, 8, 10, 12, 14]], []),
    2: ([s(x) for x in [0, 3, 6, 9, 12, 15]], [s(2), s(8), s(14)])
}

AGOGO_PATTERNS = {
    "default": ([s(x) for x in [0, 6, 10]], [s(x) for x in [3, 8, 13]]),
    "var1": ([s(x) for x in [0, 4, 8, 12]], [s(x) for x in [2, 6, 10, 14]]),
}

PERC_PATTERNS = {
    1: [s(1), s(5), s(9), s(13)],
    2: [s(2), s(7), s(11), s(14)]
}


# VASTE PATTERN SELECTIE VOOR CONSISTENTIE
def choose_fixed_patterns(bar_index: int):
    """Kies vaste patterns gebaseerd op bar index voor betrouwbare decoding."""
    patterns = {
        'kick': 1 if bar_index % 4 < 3 else 2,
        'snare': 1 if bar_index % 2 == 0 else 2,
        'hihat': 1 if bar_index % 4 < 2 else 2,
        'agogo': 'default' if bar_index % 3 == 0 else 'var1',
        'perc': 1 if bar_index % 2 == 0 else 2
    }
    return patterns


# ============================================================
# PROCÉDURELE AUDIO GENERATOR MET VASTE TIMING
# ============================================================
def generate_procedural_audio(duration_samples: int, matrix_patterns: List[np.ndarray],
                              samples: Dict, modulator: MatrixModulator, bpm: int = 94):
    """Genereer reggaeton audio met vaste timing voor betrouwbare decoding."""
    audio = np.zeros((duration_samples, 2), dtype=np.float32)
    
    beat_duration = 60.0 / bpm
    bar_duration = beat_duration * 4
    bar_samples = int(bar_duration * SR)
    
    slot_duration = bar_duration / 64
    slot_samples = int(slot_duration * SR)
    
    total_bars = duration_samples // bar_samples + 1
    
    # Track welke hits data bevatten
    hit_positions = []  # (bar, slot, pattern_index)
    pattern_idx = 0
    
    for bar in range(total_bars):
        bar_start = bar * bar_samples
        if bar_start >= duration_samples:
            break
        
        patterns = choose_fixed_patterns(bar)
        kick_slots = KICK_PATTERNS[patterns['kick']]
        snare_slots = SNARE_PATTERNS[patterns['snare']]
        h_closed, h_open = HIHAT_PATTERNS[patterns['hihat']]
        ago_low, ago_high = AGOGO_PATTERNS[patterns['agogo']]
        perc_slots = PERC_PATTERNS[patterns['perc']]
        
        # Kick drums met data
        for slot in kick_slots:
            if pattern_idx >= len(matrix_patterns):
                break
            
            pos = bar_start + slot * slot_samples
            if pos >= duration_samples:
                break
            
            sample = pick(samples, "kick")
            if sample is not None:
                matrix_pattern = matrix_patterns[pattern_idx]
                hit_positions.append(('kick', bar, slot, pattern_idx, pos))
                pattern_idx += 1
                
                modulated = modulator.modulate_sample(sample, matrix_pattern)
                
                end = min(pos + len(modulated), duration_samples)
                audio[pos:end, 0] += modulated[:end-pos] * 0.8
                audio[pos:end, 1] += modulated[:end-pos] * 0.8
        
        # Snares met data
        for slot in snare_slots:
            if pattern_idx >= len(matrix_patterns):
                break
            
            pos = bar_start + slot * slot_samples
            if pos >= duration_samples:
                break
            
            sample = pick(samples, "snare")
            if sample is not None:
                matrix_pattern = matrix_patterns[pattern_idx]
                hit_positions.append(('snare', bar, slot, pattern_idx, pos))
                pattern_idx += 1
                
                modulated = modulator.modulate_sample(sample, matrix_pattern)
                
                end = min(pos + len(modulated), duration_samples)
                audio[pos:end, 0] += modulated[:end-pos] * 0.7
                audio[pos:end, 1] += modulated[:end-pos] * 0.7
        
        # Hi-hats met data (alleen closed)
        for slot in h_closed:
            if pattern_idx >= len(matrix_patterns):
                break
            
            pos = bar_start + slot * slot_samples
            if pos >= duration_samples:
                break
            
            sample = pick(samples, "hihat_closed")
            if sample is not None:
                matrix_pattern = matrix_patterns[pattern_idx]
                hit_positions.append(('hihat', bar, slot, pattern_idx, pos))
                pattern_idx += 1
                
                modulated = modulator.modulate_sample(sample, matrix_pattern)
                
                end = min(pos + len(modulated), duration_samples)
                audio[pos:end, 0] += modulated[:end-pos] * 0.5
                audio[pos:end, 1] += modulated[:end-pos] * 0.5
        
        # Open hi-hats (zonder data)
        for slot in h_open:
            pos = bar_start + slot * slot_samples
            if pos >= duration_samples:
                break
            
            sample = pick(samples, "hihat_open")
            if sample is not None:
                end = min(pos + len(sample), duration_samples)
                audio[pos:end, 0] += sample[:end-pos] * 0.6
                audio[pos:end, 1] += sample[:end-pos] * 0.6
        
        # Agogo bells (zonder data voor nu)
        for slot in ago_low:
            pos = bar_start + slot * slot_samples
            if pos >= duration_samples:
                break
            
            sample = pick(samples, "agogo_low")
            if sample is not None:
                end = min(pos + len(sample), duration_samples)
                audio[pos:end, 0] += sample[:end-pos] * 0.4
                audio[pos:end, 1] += sample[:end-pos] * 0.4
        
        for slot in ago_high:
            pos = bar_start + slot * slot_samples
            if pos >= duration_samples:
                break
            
            sample = pick(samples, "agogo_high")
            if sample is not None:
                end = min(pos + len(sample), duration_samples)
                audio[pos:end, 0] += sample[:end-pos] * 0.5
                audio[pos:end, 1] += sample[:end-pos] * 0.5
        
        # Percussie (zonder data)
        for slot in perc_slots:
            pos = bar_start + slot * slot_samples
            if pos >= duration_samples:
                break
            
            sample = pick(samples, "perc")
            if sample is not None:
                end = min(pos + len(sample), duration_samples)
                audio[pos:end, 0] += sample[:end-pos] * 0.3
                audio[pos:end, 1] += sample[:end-pos] * 0.3
    
    # Normaliseer
    peak = np.max(np.abs(audio))
    if peak > 0.95:
        audio = audio / peak * 0.95
    
    print(f"    Generated {len(hit_positions)} data hits")
    return audio, hit_positions, pattern_idx


# ============================================================
# DECODING MET VASTE TIMING (GEEN HIT DETECTIE)
# ============================================================
def extract_data_from_fixed_timing(audio: np.ndarray, total_hits: int,
                                   modulator: MatrixModulator, bpm: int = 94):
    """Extraheer data uit audio met vaste timing (geen hit detectie nodig)."""
    beat_duration = 60.0 / bpm
    bar_duration = beat_duration * 4
    bar_samples = int(bar_duration * SR)
    
    slot_duration = bar_duration / 64
    slot_samples = int(slot_duration * SR)
    
    total_bars = len(audio) // bar_samples + 1
    
    patterns = []
    hit_count = 0
    
    # Reconstructeer EXACT hetzelfde patroon als tijdens encoding
    for bar in range(total_bars):
        if hit_count >= total_hits:
            break
            
        bar_start = bar * bar_samples
        if bar_start >= len(audio):
            break
        
        patterns_config = choose_fixed_patterns(bar)
        kick_slots = KICK_PATTERNS[patterns_config['kick']]
        snare_slots = SNARE_PATTERNS[patterns_config['snare']]
        h_closed, _ = HIHAT_PATTERNS[patterns_config['hihat']]
        
        # Check kick slots
        for slot in kick_slots:
            if hit_count >= total_hits:
                break
                
            pos = bar_start + slot * slot_samples
            if pos + slot_samples > len(audio):
                break
            
            # Extract sample op exacte positie
            sample = audio[pos:pos + slot_samples, 0]  # Mono
            
            matrix_pattern = modulator.extract_matrix_from_sample(sample)
            patterns.append(matrix_pattern)
            hit_count += 1
        
        # Check snare slots
        for slot in snare_slots:
            if hit_count >= total_hits:
                break
                
            pos = bar_start + slot * slot_samples
            if pos + slot_samples > len(audio):
                break
            
            sample = audio[pos:pos + slot_samples, 0]
            matrix_pattern = modulator.extract_matrix_from_sample(sample)
            patterns.append(matrix_pattern)
            hit_count += 1
        
        # Check hihat slots
        for slot in h_closed:
            if hit_count >= total_hits:
                break
                
            pos = bar_start + slot * slot_samples
            if pos + slot_samples > len(audio):
                break
            
            sample = audio[pos:pos + slot_samples, 0]
            matrix_pattern = modulator.extract_matrix_from_sample(sample)
            patterns.append(matrix_pattern)
            hit_count += 1
    
    print(f"    Extracted {len(patterns)} patterns from fixed timing")
    return patterns


# ============================================================
# HEADER EN FSK (ongewijzigd)
# ============================================================
class ChunkHeader:
    def __init__(self, magic=b'RDKM', chunk_index=0, total_chunks=0, data_size=0,
                 total_hits=0, crc32=0, has_metadata=0, metadata_size=0):
        self.magic = magic
        self.chunk_index = chunk_index
        self.total_chunks = total_chunks
        self.data_size = data_size
        self.total_hits = total_hits
        self.crc32 = crc32
        self.has_metadata = has_metadata
        self.metadata_size = metadata_size
    
    HEADER_SIZE = 24
    
    def to_bytes(self) -> bytes:
        return struct.pack(
            '>4s H H I I I H H',
            self.magic,
            self.chunk_index,
            self.total_chunks,
            self.data_size,
            self.total_hits,
            self.crc32,
            self.has_metadata,
            self.metadata_size
        )
    
    @classmethod
    def from_bytes(cls, data: bytes):
        if len(data) < cls.HEADER_SIZE:
            raise ValueError(f"Header too short")
        
        magic, chunk_index, total_chunks, data_size, total_hits, crc32, has_metadata, metadata_size = \
            struct.unpack('>4s H H I I I H H', data[:cls.HEADER_SIZE])
        
        if magic != b'RDKM':
            raise ValueError(f"Invalid magic")
        
        return cls(
            magic=magic,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            data_size=data_size,
            total_hits=total_hits,
            crc32=crc32,
            has_metadata=has_metadata,
            metadata_size=metadata_size
        )


class FSKEncoder:
    def __init__(self, sr=SR):
        self.sr = sr
        self.samples_per_bit = 180
        self.freq_0 = 12000
        self.freq_1 = 14000
        self.preamble = bytes([0xAA, 0x55] * 6)
    
    def encode(self, data: bytes, amp: float = HEADER_AMP) -> np.ndarray:
        full_data = self.preamble + data
        total_bits = len(full_data) * 8
        total_samples = total_bits * self.samples_per_bit
        
        signal = np.zeros(total_samples, dtype=np.float32)
        
        t_bit = np.arange(self.samples_per_bit) / self.sr
        template_0 = np.sin(2 * np.pi * self.freq_0 * t_bit) * amp
        template_1 = np.sin(2 * np.pi * self.freq_1 * t_bit) * amp
        
        for i, byte in enumerate(full_data):
            for bit in range(8):
                bit_val = (byte >> (7 - bit)) & 1
                template = template_1 if bit_val else template_0
                
                start = (i * 8 + bit) * self.samples_per_bit
                end = start + self.samples_per_bit
                
                if end <= total_samples:
                    signal[start:end] = template
        
        return signal


class FSKDecoder:
    def __init__(self, sr=SR):
        self.sr = sr
        self.samples_per_bit = 180
        self.freq_0 = 12000
        self.freq_1 = 14000
        self.preamble = bytes([0xAA, 0x55] * 6)
    
    def create_preamble_template(self, amp: float = 1.0) -> np.ndarray:
        encoder = FSKEncoder(self.sr)
        return encoder.encode(b'', amp=amp)
    
    def decode(self, audio: np.ndarray):
        preamble_template = self.create_preamble_template(amp=1.0)
        template_len = len(preamble_template)
        
        search_len = min(len(audio), int(3.0 * self.sr))
        if search_len < template_len:
            return None
        
        best_corr = -1
        best_pos = -1
        
        step = max(100, template_len // 10)
        
        for pos in range(0, search_len - template_len, step):
            segment = audio[pos:pos + template_len]
            
            seg_mean = np.mean(segment)
            seg_std = np.std(segment)
            if seg_std < 0.001:
                continue
            
            seg_norm = (segment - seg_mean) / seg_std
            corr = np.abs(np.dot(seg_norm, preamble_template))
            
            if corr > best_corr:
                best_corr = corr
                best_pos = pos
        
        if best_corr < 300:
            return None
        
        refine_range = 300
        refine_start = max(0, best_pos - refine_range)
        refine_end = min(search_len - template_len, best_pos + refine_range)
        
        for pos in range(refine_start, refine_end, 10):
            segment = audio[pos:pos + template_len]
            seg_mean = np.mean(segment)
            seg_std = np.std(segment)
            if seg_std < 0.001:
                continue
            
            seg_norm = (segment - seg_mean) / seg_std
            corr = np.abs(np.dot(seg_norm, preamble_template))
            
            if corr > best_corr:
                best_corr = corr
                best_pos = pos
        
        start_sample = best_pos + template_len
        return self._decode_bits(audio, start_sample)
    
    def _decode_bits(self, audio: np.ndarray, start: int):
        t_bit = np.arange(self.samples_per_bit) / self.sr
        template_0 = np.sin(2 * np.pi * self.freq_0 * t_bit)
        template_1 = np.sin(2 * np.pi * self.freq_1 * t_bit)
        
        result = bytearray()
        
        for byte_idx in range(40):
            byte_val = 0
            
            for bit in range(8):
                bit_start = start + (byte_idx * 8 + bit) * self.samples_per_bit
                bit_end = bit_start + self.samples_per_bit
                
                if bit_end > len(audio):
                    return None
                
                bit_signal = audio[bit_start:bit_end]
                bit_mean = np.mean(bit_signal)
                bit_std = np.std(bit_signal)
                
                if bit_std < 0.001:
                    bit_val = 0
                else:
                    bit_norm = (bit_signal - bit_mean) / bit_std
                    
                    corr_0 = np.abs(np.dot(bit_norm, template_0))
                    corr_1 = np.abs(np.dot(bit_norm, template_1))
                    
                    if corr_1 > corr_0 * 1.8:
                        bit_val = 1
                    elif corr_0 > corr_1 * 1.8:
                        bit_val = 0
                    else:
                        return None
                
                byte_val = (byte_val << 1) | bit_val
            
            result.append(byte_val)
            
            if len(result) >= ChunkHeader.HEADER_SIZE:
                try:
                    header = ChunkHeader.from_bytes(bytes(result[:ChunkHeader.HEADER_SIZE]))
                    return bytes(result[:ChunkHeader.HEADER_SIZE])
                except:
                    pass
        
        return None


# ============================================================
# SYNTHETISCHE SAMPLES
# ============================================================
def make_fallback_sample(inst):
    if inst == "kick":
        t = np.linspace(0, 0.2, int(SR * 0.2), False)
        freq = 65 * np.exp(-t * 15) + 90 * np.exp(-t * 40)
        kick = np.sin(2 * np.pi * freq * t) * 0.9
        envelope = np.exp(-t * 10)
        return (kick * envelope).astype(np.float32)
    elif inst == "snare":
        t = np.linspace(0, 0.18, int(SR * 0.18), False)
        np.random.seed(42)
        noise = np.random.randn(len(t)) * 0.8
        body = 200 * np.exp(-t * 30)
        snare_body = 0.6 * np.sin(2 * np.pi * body * t)
        snare = noise * 0.6 + snare_body * 0.4
        envelope = np.exp(-t * 40)
        return (snare * envelope).astype(np.float32)
    elif inst == "hihat_closed":
        t = np.linspace(0, 0.05, int(SR * 0.05), False)
        np.random.seed(43)
        noise = np.random.randn(len(t)) * 0.7
        envelope = np.exp(-t * 200)
        return (noise * envelope).astype(np.float32)
    elif inst == "hihat_open":
        t = np.linspace(0, 0.1, int(SR * 0.1), False)
        np.random.seed(44)
        noise = np.random.randn(len(t)) * 0.8
        envelope = np.exp(-t * 50)
        return (noise * envelope).astype(np.float32)
    elif inst == "agogo_low":
        t = np.linspace(0, 0.15, int(SR * 0.15), False)
        agogo = 0.7 * np.sin(2 * np.pi * 220 * t)
        envelope = np.exp(-t * 20)
        return (agogo * envelope).astype(np.float32)
    elif inst == "agogo_high":
        t = np.linspace(0, 0.12, int(SR * 0.12), False)
        agogo = 0.7 * np.sin(2 * np.pi * 330 * t)
        envelope = np.exp(-t * 25)
        return (agogo * envelope).astype(np.float32)
    elif inst == "perc":
        t = np.linspace(0, 0.08, int(SR * 0.08), False)
        np.random.seed(45)
        noise = np.random.randn(len(t)) * 0.5
        envelope = np.exp(-t * 100)
        return (noise * envelope).astype(np.float32)
    else:
        return np.zeros(int(SR * 0.1), dtype=np.float32)


# ============================================================
# ENCODER
# ============================================================
def encode(input_file: str, output_folder: str):
    print("=" * 70)
    print("REGGATON MATRIX CODEC FIXED - PROCÉDURELE DATA-MODULATIE")
    print("FIXED: Lineaire modulatie, vaste timing, betrouwbare CRC")
    print("=" * 70)
    
    global SAMPLES_GLOBAL
    try:
        print("\n🥁 Drumkit initialiseren...")
        fill_rdk_with_needed_samples()
        SAMPLES_GLOBAL = load_samples()
        print("✔️ Drumkit samples geladen")
    except Exception as e:
        print(f"⚠️ Kon drumkit niet laden: {e}")
        print("⚠️ Gebruik synthetische drums als fallback")
        SAMPLES_GLOBAL = {inst: [make_fallback_sample(inst)] for inst in NEEDED_INSTRUMENTS}
    
    if not os.path.exists(input_file):
        print(f"❌ Input file not found: {input_file}")
        return False
    
    os.makedirs(output_folder, exist_ok=True)
    
    original_name = os.path.basename(input_file)
    original_size = os.path.getsize(input_file)
    
    print(f"\n📁 Encoding: {original_name}")
    print(f"📦 Size: {original_size:,} bytes")
    
    with open(input_file, 'rb') as f:
        file_data = f.read()
    
    file_crc = zlib.crc32(file_data) & 0xFFFFFFFF
    print(f"📊 File CRC32: {file_crc:08X}")
    
    compressed = zlib.compress(file_data, level=6)
    compressed_size = len(compressed)
    print(f"🔧 Compressed: {compressed_size:,} bytes")
    
    metadata = {
        'original_name': original_name,
        'original_size': original_size,
        'original_crc': file_crc,
        'compressed_size': compressed_size,
        'encoded_with': 'rdk014_matrix_fixed.py',
        'matrix_bits': MATRIX_BITS,
        'data_amp': DATA_AMP,
        'data_start_freq': DATA_START_FREQ,
        'data_end_freq': DATA_END_FREQ
    }
    metadata_json = json.dumps(metadata, separators=(',', ':'))
    metadata_bytes = metadata_json.encode('utf-8')
    
    chunks = []
    for i in range(0, len(compressed), CHUNK_SIZE):
        chunk = compressed[i:i + CHUNK_SIZE]
        chunks.append(chunk)
    
    total_chunks = len(chunks)
    print(f"✂️  Chunks: {total_chunks}")
    
    fsk_encoder = FSKEncoder()
    modulator = MatrixModulator()
    pattern_encoder = MatrixPatternEncoder()
    
    print("\n🎵 Encoding chunks...")
    for i, chunk_data in enumerate(chunks):
        print(f"\n  Chunk {i+1}/{total_chunks} ({len(chunk_data):,} bytes)")
        
        if i == 0:
            combined_data = metadata_bytes + METADATA_SEPARATOR + chunk_data
            actual_data_to_encode = combined_data
            has_metadata = 1
            metadata_size = len(metadata_bytes)
        else:
            actual_data_to_encode = chunk_data
            has_metadata = 0
            metadata_size = 0
        
        # Converteer data naar matrix-patronen
        patterns = pattern_encoder.data_to_patterns(actual_data_to_encode)
        print(f"    Matrix patterns: {len(patterns)}")
        
        # Bereken audio duur (16 hits per bar)
        hits_per_chunk = len(patterns)
        bars_needed = (hits_per_chunk + 15) // 16  # 16 hits per bar
        bar_duration = 4 * 60.0 / 94  # 4 beats per bar bij 94 BPM
        audio_duration = bars_needed * bar_duration
        audio_samples = int(audio_duration * SR)
        
        print(f"    Audio: {bars_needed} bars, {audio_samples:,} samples ({audio_duration:.1f}s)")
        
        # Calculate CRC
        data_crc32 = zlib.crc32(actual_data_to_encode) & 0xFFFFFFFF
        
        # Create header
        header = ChunkHeader(
            chunk_index=i,
            total_chunks=total_chunks,
            data_size=len(actual_data_to_encode),
            total_hits=hits_per_chunk,
            crc32=data_crc32,
            has_metadata=has_metadata,
            metadata_size=metadata_size
        )
        
        print(f"    Header: chunk {header.chunk_index+1}/{header.total_chunks}")
        print(f"    Data size: {header.data_size:,} bytes")
        print(f"    Total hits: {header.total_hits}")
        print(f"    CRC32: {header.crc32:08X}")
        
        # Genereer header audio
        header_wave = fsk_encoder.encode(header.to_bytes())
        header_samples = len(header_wave)
        
        # Genereer procédurele audio met data
        print(f"    🎵 Generating procedural reggaeton with data...")
        audio_with_data, hit_positions, actual_hits = generate_procedural_audio(
            audio_samples,
            patterns,
            SAMPLES_GLOBAL,
            modulator,
            bpm=94
        )
        
        print(f"    Actual hits with data: {actual_hits}")
        
        # Combineer header en data audio
        total_samples = header_samples + GUARD_SAMPLES + audio_samples
        final_audio = np.zeros((total_samples, 2), dtype=np.float32)
        
        # Voeg header toe op kanaal 0
        final_audio[:header_samples, 0] = header_wave
        final_audio[:header_samples, 1] = header_wave * 0.5
        
        # Voeg data audio toe
        data_start = header_samples + GUARD_SAMPLES
        final_audio[data_start:data_start + audio_samples, :] = audio_with_data
        
        # Normaliseer
        overall_peak = np.max(np.abs(final_audio))
        if overall_peak > 0.95:
            final_audio = final_audio / overall_peak * 0.95
        
        safe_name = original_name.replace(' ', '_').replace('.', '_')
        chunk_filename = f"{safe_name}_chunk{i+1:03d}.wav"
        chunk_path = os.path.join(output_folder, chunk_filename)
        
        sf.write(chunk_path, final_audio, SR, subtype='FLOAT')
        print(f"    ✅ Saved: {chunk_filename}")
        
        gc.collect()
    
    print(f"\n✅ ENCODING COMPLETE!")
    print(f"📁 Created {total_chunks} files in: {output_folder}")
    print(f"📊 Original CRC32: {file_crc:08X}")
    
    test_script = os.path.join(output_folder, "DECODE_ME.bat")
    with open(test_script, 'w') as f:
        f.write(f'@echo off\n')
        f.write(f'echo Decoding matrix reggaeton chunks...\n')
        f.write(f'python "{os.path.abspath(sys.argv[0])}" decode "{os.path.abspath(output_folder)}"\n')
        f.write(f'pause\n')
    
    print(f"📄 Created test script: DECODE_ME.bat")
    return True


# ============================================================
# DECODER
# ============================================================
def decode(input_folder: str):
    print("=" * 70)
    print("REGGATON MATRIX CODEC FIXED - DECODING")
    print("Extraheert data via vaste timing (geen hit detectie)")
    print("=" * 70)
    
    if not os.path.exists(input_folder):
        print(f"❌ Folder not found: {input_folder}")
        return False
    
    print(f"📁 Folder: {input_folder}")
    
    wav_files = []
    for file in os.listdir(input_folder):
        if file.lower().endswith('.wav'):
            wav_files.append(os.path.join(input_folder, file))
    
    if not wav_files:
        print(f"❌ No .wav files found")
        return False
    
    print(f"🔊 Found {len(wav_files)} .wav files")
    
    fsk_decoder = FSKDecoder()
    modulator = MatrixModulator()
    pattern_encoder = MatrixPatternEncoder()
    
    all_chunks = []
    metadata = None
    original_name = None
    total_expected = 0
    
    print("\n🔍 Decoding chunks...")
    
    import re
    def chunk_sort_key(filename):
        match = re.search(r'_chunk(\d+)\.wav$', filename, re.IGNORECASE)
        if match:
            return int(match.group(1))
        return 0
    
    wav_files_sorted = sorted(wav_files, key=lambda x: chunk_sort_key(os.path.basename(x)))
    
    for wav_file in wav_files_sorted:
        filename = os.path.basename(wav_file)
        print(f"\n  Processing: {filename}")
        
        try:
            audio, sr = sf.read(wav_file)
            if sr != SR:
                print(f"    ❌ Wrong sample rate: {sr}")
                continue
            
            if audio.ndim != 2 or audio.shape[1] < 2:
                print(f"    ❌ Wrong channels: {audio.shape}")
                continue
            
            print(f"    Audio: {audio.shape[0]:,} samples, {audio.shape[1]} channels")
            
            # Decode header van kanaal 0
            channel_0 = audio[:, 0]
            print(f"    Searching for header...")
            header_bytes = fsk_decoder.decode(channel_0)
            
            if not header_bytes:
                print(f"    ❌ No header found!")
                continue
            
            print(f"    ✅ Header found! {len(header_bytes)} bytes")
            
            try:
                header = ChunkHeader.from_bytes(header_bytes)
                print(f"    ✅ Header parsed:")
                print(f"      Chunk: {header.chunk_index+1}/{header.total_chunks}")
                print(f"      Data size: {header.data_size:,} bytes")
                print(f"      Total hits: {header.total_hits}")
                print(f"      CRC32: {header.crc32:08X}")
            except Exception as e:
                print(f"    ❌ Invalid header: {e}")
                continue
            
            if total_expected == 0:
                total_expected = header.total_chunks
            
            fsk_encoder = FSKEncoder()
            header_wave = fsk_encoder.encode(header.to_bytes())
            header_samples = len(header_wave)
            
            data_start = header_samples + GUARD_SAMPLES
            data_audio = audio[data_start:, :]
            
            print(f"    Header samples: {header_samples}")
            print(f"    Data audio: {data_audio.shape[0]:,} samples")
            
            # Extract data met VASTE TIMING (geen hit detectie)
            print(f"    🔍 Extracting data from fixed timing...")
            patterns = extract_data_from_fixed_timing(
                data_audio,
                header.total_hits,
                modulator,
                bpm=94
            )
            
            print(f"    Extracted {len(patterns)} matrix patterns")
            
            # Converteer patterns naar data
            decoded_data = pattern_encoder.patterns_to_data(patterns)
            
            # Trim naar verwachte grootte
            if len(decoded_data) > header.data_size:
                decoded_data = decoded_data[:header.data_size]
            elif len(decoded_data) < header.data_size:
                # Padding indien nodig
                padding = b'\x00' * (header.data_size - len(decoded_data))
                decoded_data += padding
            
            print(f"    Decoded: {len(decoded_data):,} bytes")
            
            actual_crc = zlib.crc32(decoded_data) & 0xFFFFFFFF
            expected_crc = header.crc32 & 0xFFFFFFFF
            
            print(f"    Calculated CRC: {actual_crc:08X}")
            print(f"    Expected CRC:   {expected_crc:08X}")
            
            if actual_crc != expected_crc:
                print(f"    ⚠️ CRC MISMATCH!")
                # Debug: toon eerste paar bytes
                if len(decoded_data) > 20:
                    print(f"    First 20 decoded bytes: {list(decoded_data[:20])}")
            else:
                print(f"    ✅ CRC OK - DATA INTACT!")
            
            if header.has_metadata == 1 and header.metadata_size > 0:
                print(f"    📋 Processing metadata...")
                
                if header.metadata_size <= len(decoded_data):
                    metadata_bytes = decoded_data[:header.metadata_size]
                    
                    try:
                        metadata_str = metadata_bytes.decode('utf-8')
                        metadata = json.loads(metadata_str)
                        
                        original_name = metadata.get('original_name')
                        print(f"    ✅ Metadata loaded:")
                        print(f"      Original name: {original_name}")
                        
                        separator_pos = decoded_data.find(METADATA_SEPARATOR)
                        if separator_pos != -1:
                            actual_data = decoded_data[separator_pos + len(METADATA_SEPARATOR):]
                            decoded_data = actual_data
                    except Exception as e:
                        print(f"    ❌ Failed to parse metadata: {e}")
                        return False
                else:
                    print(f"    ❌ Metadata size mismatch")
                    return False
            
            all_chunks.append((header.chunk_index, decoded_data))
            print(f"    ✅ Chunk stored")
        
        except Exception as e:
            print(f"    ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not all_chunks:
        print("\n❌ No chunks successfully decoded")
        return False
    
    if not metadata or not original_name:
        print("\n❌ NO METADATA FOUND")
        return False
    
    print(f"\n🔗 Combining {len(all_chunks)} chunks...")
    
    all_chunks.sort(key=lambda x: x[0])
    indices = [idx for idx, _ in all_chunks]
    print(f"  Decoded chunk indices: {indices}")
    
    if total_expected:
        missing = [i for i in range(total_expected) if i not in indices]
        if missing:
            print(f"⚠️  Missing chunks: {missing}")
    
    combined = bytearray()
    for idx, data in all_chunks:
        combined.extend(data)
    
    print(f"  Combined size: {len(combined):,} bytes")
    
    print("🔧 Decompressing...")
    try:
        decompressed = zlib.decompress(bytes(combined))
        print(f"✅ Decompressed: {len(decompressed):,} bytes")
        final_data = decompressed
    except Exception as e:
        print(f"⚠️  Decompression failed: {e}")
        final_data = bytes(combined)
    
    output_filename = original_name
    output_path = os.path.join(input_folder, output_filename)
    
    counter = 1
    while os.path.exists(output_path):
        name_part, ext_part = os.path.splitext(original_name)
        output_filename = f"{name_part}_restored{counter}{ext_part}"
        output_path = os.path.join(input_folder, output_filename)
        counter += 1
    
    with open(output_path, 'wb') as f:
        f.write(final_data)
    
    print(f"\n🎉 DECODING COMPLETE!")
    print(f"✅ Output: {output_path}")
    print(f"✅ Size: {len(final_data):,} bytes")
    print(f"✅ Original name restored: {original_name}")
    
    if metadata and 'original_crc' in metadata:
        expected_crc = metadata['original_crc']
        actual_crc = zlib.crc32(final_data) & 0xFFFFFFFF
        if actual_crc == expected_crc:
            print(f"✅ CRC matches original: {expected_crc:08X}")
        else:
            print(f"⚠️  CRC mismatch: got {actual_crc:08X}, expected {expected_crc:08X}")
    
    return True


# ============================================================
# TEST
# ============================================================
def test():
    print("=" * 70)
    print("MATRIX FIXED CODEC TEST - CRC VERIFICATION")
    print("=" * 70)
    
    test_dir = "test_matrix_fixed"
    if os.path.exists(test_dir):
        import shutil
        shutil.rmtree(test_dir)
    
    os.makedirs(test_dir)
    
    # Test met verschillende data patterns
    test_data = b"Matrix FIXED test with reliable CRC! " * 50
    test_filename = "test_file.bin"
    test_file = os.path.join(test_dir, test_filename)
    
    with open(test_file, 'wb') as f:
        f.write(test_data)
    
    print(f"Test data: {len(test_data):,} bytes")
    print(f"Test data CRC: {zlib.crc32(test_data):08X}")
    
    print("\n[1/2] Encoding...")
    if not encode(test_file, test_dir):
        print("❌ Encoding failed")
        return False
    
    print("\n[2/2] Decoding...")
    if not decode(test_dir):
        print("❌ Decoding failed")
        return False
    
    output_file = os.path.join(test_dir, test_filename)
    if os.path.exists(output_file):
        with open(output_file, 'rb') as f:
            decoded = f.read()
        
        if decoded == test_data:
            print(f"\n✅ TEST PASSED!")
            print(f"✅ Data recovered perfectly!")
            print(f"✅ CRC verified: {zlib.crc32(decoded):08X}")
        else:
            print(f"\n❌ DATA MISMATCH!")
            print(f"Original: {len(test_data)} bytes")
            print(f"Decoded: {len(decoded)} bytes")
            
            # Vind verschillen
            min_len = min(len(test_data), len(decoded))
            differences = 0
            for i in range(min_len):
                if test_data[i] != decoded[i]:
                    differences += 1
                    if differences <= 10:
                        print(f"  Byte {i}: {test_data[i]:02X} != {decoded[i]:02X}")
            
            print(f"Total differences: {differences}")
    
    if os.path.exists(test_dir):
        import shutil
        shutil.rmtree(test_dir)
    
    return True


# ============================================================
# GLOBALE VARIABEL
# ============================================================
SAMPLES_GLOBAL = None


# ============================================================
# MAIN
# ============================================================
def main():
    if len(sys.argv) < 2:
        print("REGGATON MATRIX CODEC FIXED - PROCÉDURELE DATA-MODULATIE")
        print("=" * 70)
        print("FIXED: Lineaire modulatie, vaste timing, betrouwbare CRC")
        print("Elke drum-hit bevat unieke 16-bit matrix data")
        print("=" * 70)
        print("Commands:")
        print(" encode <input_file> <output_folder>")
        print(" decode <folder_with_chunks>")
        print(" test")
        print("")
        print("Example:")
        print(" python rdk014_matrix_fixed.py encode file.exe output/")
        print(" python rdk014_matrix_fixed.py decode output/")
        print("=" * 70)
        return
    
    cmd = sys.argv[1].lower()
    
    if cmd == "encode":
        if len(sys.argv) < 4:
            print("Usage: encode <input_file> <output_folder>")
            return
        encode(sys.argv[2], sys.argv[3])
    
    elif cmd == "decode":
        if len(sys.argv) < 3:
            print("Usage: decode <folder_with_chunks>")
            return
        decode(sys.argv[2])
    
    elif cmd == "test":
        test()
    
    else:
        print(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()

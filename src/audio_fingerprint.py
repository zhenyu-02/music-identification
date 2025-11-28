"""
Core Audio Fingerprinting Algorithm (Shazam-like Implementation)

This module implements the key DSP components:
1. Short-Time Fourier Transform (STFT) for time-frequency analysis
2. Constellation Map extraction (local peak detection)
3. Combinatorial Hashing for fingerprint generation
"""

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter
import librosa
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class FingerprintConfig:
    """Configuration for audio fingerprinting"""
    # STFT Parameters
    sample_rate: int = 22050       # Target sample rate
    n_fft: int = 2048              # FFT window size
    hop_length: int = 512          # Hop length between frames
    win_length: int = 2048         # Window length
    
    # Peak Detection Parameters
    peak_neighborhood_size: Tuple[int, int] = (20, 20)  # (freq, time) neighborhood
    min_amplitude: float = 10.0    # Minimum amplitude threshold (dB)
    
    # Hash Generation Parameters
    target_zone_t: int = 200       # Target zone time range (frames)
    target_zone_f: int = 50        # Target zone frequency range (bins)
    fan_out: int = 15              # Number of target points per anchor
    
    # Fingerprint bits
    freq_bits: int = 10            # Bits for frequency encoding
    delta_t_bits: int = 12         # Bits for time difference encoding


class AudioFingerprinter:
    """
    Audio Fingerprinting Engine based on Shazam Algorithm
    
    Key DSP Concepts:
    - Windowing (Hanning window) to reduce spectral leakage
    - FFT to convert time-domain signal to frequency-domain
    - Spectrogram: 2D representation of frequency content over time
    - Peak detection: Find local maxima representing prominent frequencies
    """
    
    def __init__(self, config: Optional[FingerprintConfig] = None):
        self.config = config or FingerprintConfig()
    
    def load_audio(self, audio_path: str, duration: Optional[float] = None, 
                   offset: float = 0.0) -> Tuple[np.ndarray, int]:
        """
        Load audio file and convert to mono
        
        Args:
            audio_path: Path to audio file
            duration: Duration in seconds (None for full file)
            offset: Start offset in seconds
        
        Returns:
            Tuple of (audio signal, sample rate)
        """
        y, sr = librosa.load(
            audio_path, 
            sr=self.config.sample_rate,
            duration=duration,
            offset=offset,
            mono=True
        )
        return y, sr
    
    def compute_spectrogram(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute Short-Time Fourier Transform (STFT)
        
        DSP Knowledge:
        - STFT divides signal into short overlapping segments
        - Each segment is windowed (Hanning) to reduce spectral leakage
        - FFT is applied to each windowed segment
        - Result: Complex spectrogram showing frequency content over time
        
        Args:
            y: Audio signal
        
        Returns:
            Tuple of (spectrogram in dB, frequency bins, time frames)
        """
        # Compute STFT with Hanning window
        stft = librosa.stft(
            y,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            window='hann'
        )
        
        # Convert to magnitude spectrogram in dB
        spectrogram_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
        
        # Get frequency and time axes
        frequencies = librosa.fft_frequencies(sr=self.config.sample_rate, n_fft=self.config.n_fft)
        times = librosa.frames_to_time(
            np.arange(spectrogram_db.shape[1]),
            sr=self.config.sample_rate,
            hop_length=self.config.hop_length
        )
        
        return spectrogram_db, frequencies, times
    
    def find_peaks(self, spectrogram_db: np.ndarray) -> List[Tuple[int, int]]:
        """
        Find local peaks in spectrogram (Constellation Map)
        
        DSP Knowledge:
        - Local maxima represent prominent frequency components
        - These peaks are stable under noise and distortion
        - Sparse representation: only ~100-200 points per second of audio
        
        Args:
            spectrogram_db: Spectrogram in dB scale
        
        Returns:
            List of (frequency_bin, time_frame) tuples representing peaks
        """
        # Apply maximum filter to find local maxima
        neighborhood = self.config.peak_neighborhood_size
        local_max = maximum_filter(spectrogram_db, size=neighborhood)
        
        # Find peaks: points equal to local maximum and above threshold
        is_peak = (spectrogram_db == local_max) & (spectrogram_db > self.config.min_amplitude - 80)
        
        # Get coordinates of peaks
        freq_indices, time_indices = np.where(is_peak)
        
        # Sort by time for consistent ordering
        sorted_indices = np.argsort(time_indices)
        peaks = [(freq_indices[i], time_indices[i]) for i in sorted_indices]
        
        return peaks
    
    def generate_hashes(self, peaks: List[Tuple[int, int]], 
                        song_id: Optional[int] = None) -> List[Tuple[int, int, int]]:
        """
        Generate fingerprint hashes using combinatorial hashing
        
        Hash Structure:
        - Anchor Point: (f1, t1) - a peak used as reference
        - Target Point: (f2, t2) - another peak in the target zone
        - Hash Key: combines f1, f2, and (t2 - t1)
        - Hash Value: (song_id, t1) - identifies song and position
        
        Args:
            peaks: List of (freq, time) peak coordinates
            song_id: Optional song identifier
        
        Returns:
            List of (hash_key, song_id, anchor_time) tuples
        """
        hashes = []
        
        for i, (f1, t1) in enumerate(peaks):
            # Look for target points in the target zone
            targets_found = 0
            
            for j in range(i + 1, len(peaks)):
                if targets_found >= self.config.fan_out:
                    break
                
                f2, t2 = peaks[j]
                delta_t = t2 - t1
                delta_f = abs(f2 - f1)
                
                # Check if within target zone
                if 1 <= delta_t <= self.config.target_zone_t and delta_f <= self.config.target_zone_f:
                    # Create hash from frequency pair and time difference
                    # Hash encoding: [f1 (10 bits) | f2 (10 bits) | delta_t (12 bits)]
                    hash_key = (
                        (f1 & ((1 << self.config.freq_bits) - 1)) << (self.config.freq_bits + self.config.delta_t_bits) |
                        (f2 & ((1 << self.config.freq_bits) - 1)) << self.config.delta_t_bits |
                        (delta_t & ((1 << self.config.delta_t_bits) - 1))
                    )
                    
                    hashes.append((hash_key, song_id, t1))
                    targets_found += 1
        
        return hashes
    
    def fingerprint_audio(self, audio_path: str, song_id: int,
                          duration: Optional[float] = None,
                          offset: float = 0.0) -> List[Tuple[int, int, int]]:
        """
        Complete fingerprinting pipeline for an audio file
        
        Args:
            audio_path: Path to audio file
            song_id: Identifier for this song
            duration: Optional duration to process
            offset: Start offset in seconds
        
        Returns:
            List of fingerprint hashes
        """
        # Load audio
        y, sr = self.load_audio(audio_path, duration=duration, offset=offset)
        
        # Compute spectrogram
        spectrogram_db, _, _ = self.compute_spectrogram(y)
        
        # Find peaks
        peaks = self.find_peaks(spectrogram_db)
        
        # Generate hashes
        hashes = self.generate_hashes(peaks, song_id)
        
        return hashes
    
    def fingerprint_signal(self, y: np.ndarray, song_id: int = 0) -> List[Tuple[int, int, int]]:
        """
        Fingerprint an audio signal directly (for query processing)
        
        Args:
            y: Audio signal
            song_id: Identifier (usually 0 for queries)
        
        Returns:
            List of fingerprint hashes
        """
        # Compute spectrogram
        spectrogram_db, _, _ = self.compute_spectrogram(y)
        
        # Find peaks
        peaks = self.find_peaks(spectrogram_db)
        
        # Generate hashes
        hashes = self.generate_hashes(peaks, song_id)
        
        return hashes
    
    def get_visualization_data(self, audio_path: str, 
                               duration: Optional[float] = None,
                               offset: float = 0.0) -> Dict:
        """
        Get data for visualization (spectrogram, peaks, etc.)
        
        Args:
            audio_path: Path to audio file
            duration: Optional duration
            offset: Start offset
        
        Returns:
            Dictionary containing visualization data
        """
        y, sr = self.load_audio(audio_path, duration=duration, offset=offset)
        spectrogram_db, frequencies, times = self.compute_spectrogram(y)
        peaks = self.find_peaks(spectrogram_db)
        
        return {
            'signal': y,
            'sample_rate': sr,
            'spectrogram': spectrogram_db,
            'frequencies': frequencies,
            'times': times,
            'peaks': peaks
        }


"""
Noise and Data Augmentation Module

This module provides various noise types for testing robustness:
1. White Noise (Gaussian)
2. Environmental/Pub Noise simulation
3. Phone Recording Simulation (frequency filtering)
4. Time Stretching
5. Pitch Shifting
"""

import numpy as np
from scipy import signal
from typing import Tuple, Optional
import librosa


def add_white_noise(audio: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Add white (Gaussian) noise to audio at specified SNR
    
    DSP Knowledge:
    - SNR (Signal-to-Noise Ratio) = 10 * log10(signal_power / noise_power)
    - Higher SNR = cleaner signal, Lower SNR = more noise
    
    Args:
        audio: Input audio signal
        snr_db: Target Signal-to-Noise Ratio in decibels
    
    Returns:
        Noisy audio signal
    """
    # Calculate signal power
    signal_power = np.mean(audio ** 2)
    
    # Calculate required noise power
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    
    # Generate white noise
    noise = np.random.normal(0, np.sqrt(noise_power), len(audio))
    
    return audio + noise


def add_pink_noise(audio: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Add pink noise (1/f noise) - more realistic ambient noise
    
    Pink noise has equal energy per octave, more like natural sounds
    
    Args:
        audio: Input audio signal
        snr_db: Target SNR in decibels
    
    Returns:
        Noisy audio signal
    """
    # Generate white noise first
    white = np.random.randn(len(audio))
    
    # Apply 1/f filter using IIR
    # Pink noise approximation using first-order IIR filters
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])
    a = np.array([1, -2.494956002, 2.017265875, -0.522189400])
    pink = signal.lfilter(b, a, white)
    
    # Normalize and scale to target SNR
    signal_power = np.mean(audio ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    
    pink = pink * np.sqrt(noise_power / (np.mean(pink ** 2) + 1e-10))
    
    return audio + pink


def simulate_phone_recording(audio: np.ndarray, sr: int = 22050) -> np.ndarray:
    """
    Simulate phone/microphone recording with frequency filtering
    
    Phone recordings typically have:
    - Limited low frequency response (below 300 Hz)
    - Limited high frequency response (above 3400 Hz for telephony)
    - Added slight distortion
    
    Args:
        audio: Input audio signal
        sr: Sample rate
    
    Returns:
        Filtered audio signal
    """
    # Design bandpass filter (300 Hz - 3400 Hz for telephony simulation)
    # For smartphone, use wider band (100 Hz - 8000 Hz)
    low_freq = 100 / (sr / 2)
    high_freq = min(8000 / (sr / 2), 0.99)
    
    # Butterworth bandpass filter
    b, a = signal.butter(4, [low_freq, high_freq], btype='band')
    filtered = signal.filtfilt(b, a, audio)
    
    # Add slight non-linear distortion (soft clipping)
    threshold = 0.8 * np.max(np.abs(filtered))
    filtered = np.tanh(filtered / threshold) * threshold
    
    return filtered


def simulate_environment_noise(audio: np.ndarray, sr: int = 22050, 
                               snr_db: float = 10.0,
                               noise_type: str = 'cafe') -> np.ndarray:
    """
    Simulate environmental noise (cafe, street, etc.)
    
    Environmental noise typically has:
    - Low frequency rumble
    - Mid-range chatter/noise
    - Occasional transients
    
    Args:
        audio: Input audio signal
        sr: Sample rate
        snr_db: Target SNR
        noise_type: Type of environment ('cafe', 'street', 'office')
    
    Returns:
        Audio with environmental noise
    """
    length = len(audio)
    
    # Create base noise
    if noise_type == 'cafe':
        # Cafe: predominantly mid-frequencies, some bass rumble
        noise = np.random.randn(length)
        # Low-pass filter for rumble
        b, a = signal.butter(2, 500 / (sr / 2), btype='low')
        rumble = signal.filtfilt(b, a, np.random.randn(length)) * 0.3
        # Band-pass for chatter
        b, a = signal.butter(2, [200 / (sr / 2), 4000 / (sr / 2)], btype='band')
        chatter = signal.filtfilt(b, a, noise) * 0.7
        noise = rumble + chatter
        
    elif noise_type == 'street':
        # Street: more low frequency, traffic noise
        noise = np.random.randn(length)
        b, a = signal.butter(3, 2000 / (sr / 2), btype='low')
        noise = signal.filtfilt(b, a, noise)
        # Add occasional transients (car horns, etc.)
        transients = np.zeros(length)
        num_transients = length // (sr * 2)  # Every ~2 seconds
        for _ in range(num_transients):
            pos = np.random.randint(0, length - 1000)
            transients[pos:pos+500] = np.random.randn(500) * 0.5
        noise = noise + transients
        
    else:  # office
        # Office: low-level consistent noise, HVAC
        noise = np.random.randn(length)
        b, a = signal.butter(4, [50 / (sr / 2), 1000 / (sr / 2)], btype='band')
        noise = signal.filtfilt(b, a, noise)
    
    # Scale noise to target SNR
    signal_power = np.mean(audio ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = noise * np.sqrt(noise_power / (np.mean(noise ** 2) + 1e-10))
    
    return audio + noise


def time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
    """
    Time stretch audio without changing pitch
    
    Args:
        audio: Input audio signal
        rate: Stretch factor (>1 = slower, <1 = faster)
    
    Returns:
        Time-stretched audio
    """
    return librosa.effects.time_stretch(audio, rate=rate)


def pitch_shift(audio: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    """
    Shift pitch without changing tempo
    
    Args:
        audio: Input audio signal
        sr: Sample rate
        n_steps: Number of semitones to shift
    
    Returns:
        Pitch-shifted audio
    """
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)


def extract_segment(audio: np.ndarray, sr: int, 
                   duration: float = 3.0,
                   offset: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """
    Extract a segment from audio
    
    Args:
        audio: Input audio signal
        sr: Sample rate
        duration: Segment duration in seconds
        offset: Start offset in seconds (random if None)
    
    Returns:
        Tuple of (segment, actual_offset)
    """
    segment_samples = int(duration * sr)
    max_offset = len(audio) - segment_samples
    
    if max_offset <= 0:
        # Audio too short, return as-is
        return audio, 0.0
    
    if offset is None:
        offset = np.random.uniform(0, max_offset / sr)
    
    start_sample = int(offset * sr)
    end_sample = start_sample + segment_samples
    
    return audio[start_sample:end_sample], offset


class NoiseAugmenter:
    """
    Convenient class for applying multiple augmentations
    """
    
    def __init__(self, sr: int = 22050):
        self.sr = sr
    
    def apply(self, audio: np.ndarray, 
              augmentation: str,
              **kwargs) -> np.ndarray:
        """
        Apply augmentation by name
        
        Args:
            audio: Input audio
            augmentation: Name of augmentation
            **kwargs: Additional parameters
        
        Returns:
            Augmented audio
        """
        if augmentation == 'white_noise':
            return add_white_noise(audio, kwargs.get('snr_db', 10))
        elif augmentation == 'pink_noise':
            return add_pink_noise(audio, kwargs.get('snr_db', 10))
        elif augmentation == 'phone':
            return simulate_phone_recording(audio, self.sr)
        elif augmentation == 'cafe':
            return simulate_environment_noise(audio, self.sr, 
                                             kwargs.get('snr_db', 10), 'cafe')
        elif augmentation == 'street':
            return simulate_environment_noise(audio, self.sr,
                                             kwargs.get('snr_db', 10), 'street')
        elif augmentation == 'time_stretch':
            return time_stretch(audio, kwargs.get('rate', 1.0))
        elif augmentation == 'pitch_shift':
            return pitch_shift(audio, self.sr, kwargs.get('n_steps', 0))
        elif augmentation == 'none' or augmentation is None:
            return audio
        else:
            raise ValueError(f"Unknown augmentation: {augmentation}")
    
    def apply_multiple(self, audio: np.ndarray,
                       augmentations: list) -> np.ndarray:
        """
        Apply multiple augmentations sequentially
        
        Args:
            audio: Input audio
            augmentations: List of (name, kwargs) tuples
        
        Returns:
            Augmented audio
        """
        result = audio.copy()
        for aug_name, kwargs in augmentations:
            result = self.apply(result, aug_name, **kwargs)
        return result


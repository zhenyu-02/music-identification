"""
Visualization Module for Audio Fingerprinting

Provides visualizations for:
1. Audio waveforms
2. Spectrograms
3. Constellation maps (peak visualization)
4. Match alignment histograms
5. Experiment results (accuracy vs SNR, etc.)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Tuple, Dict, Optional
import seaborn as sns

from .audio_fingerprint import AudioFingerprinter
from .database import MatchResult


def setup_style():
    """Setup consistent plotting style"""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12


def plot_waveform(audio: np.ndarray, sr: int, 
                  title: str = "Audio Waveform",
                  ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot audio waveform
    
    Args:
        audio: Audio signal
        sr: Sample rate
        title: Plot title
        ax: Matplotlib axes (creates new if None)
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))
    
    times = np.arange(len(audio)) / sr
    ax.plot(times, audio, linewidth=0.5, color='#2E86AB')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Amplitude')
    ax.set_title(title)
    ax.set_xlim([0, times[-1]])
    
    return ax


def plot_spectrogram(spectrogram: np.ndarray, 
                     frequencies: np.ndarray,
                     times: np.ndarray,
                     title: str = "Spectrogram",
                     ax: Optional[plt.Axes] = None,
                     cmap: str = 'magma') -> plt.Axes:
    """
    Plot spectrogram
    
    Args:
        spectrogram: Spectrogram in dB
        frequencies: Frequency axis
        times: Time axis
        title: Plot title
        ax: Matplotlib axes
        cmap: Colormap
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    img = ax.pcolormesh(times, frequencies, spectrogram, 
                        shading='gouraud', cmap=cmap)
    ax.set_ylabel('Frequency (Hz)')
    ax.set_xlabel('Time (seconds)')
    ax.set_title(title)
    ax.set_ylim([0, 8000])  # Focus on audible range
    
    plt.colorbar(img, ax=ax, label='dB')
    
    return ax


def plot_constellation_map(spectrogram: np.ndarray,
                           frequencies: np.ndarray,
                           times: np.ndarray,
                           peaks: List[Tuple[int, int]],
                           title: str = "Constellation Map",
                           ax: Optional[plt.Axes] = None,
                           show_spectrogram: bool = True) -> plt.Axes:
    """
    Plot constellation map (peaks on spectrogram)
    
    This is the key visualization showing the sparse representation
    used for fingerprinting.
    
    Args:
        spectrogram: Spectrogram in dB
        frequencies: Frequency axis
        times: Time axis
        peaks: List of (freq_bin, time_frame) peaks
        title: Plot title
        ax: Matplotlib axes
        show_spectrogram: Whether to show spectrogram background
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    if show_spectrogram:
        ax.pcolormesh(times, frequencies, spectrogram, 
                      shading='gouraud', cmap='gray_r', alpha=0.3)
    
    # Plot peaks
    peak_times = [times[min(t, len(times)-1)] for f, t in peaks]
    peak_freqs = [frequencies[min(f, len(frequencies)-1)] for f, t in peaks]
    
    ax.scatter(peak_times, peak_freqs, c='#E63946', s=8, alpha=0.7, 
               marker='o', label=f'Peaks ({len(peaks)} points)')
    
    ax.set_ylabel('Frequency (Hz)')
    ax.set_xlabel('Time (seconds)')
    ax.set_title(title)
    ax.set_ylim([0, 8000])
    ax.legend(loc='upper right')
    
    return ax


def plot_hash_pairs(spectrogram: np.ndarray,
                    frequencies: np.ndarray,
                    times: np.ndarray,
                    peaks: List[Tuple[int, int]],
                    num_pairs: int = 20,
                    title: str = "Fingerprint Hash Pairs",
                    ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Visualize how hash pairs are formed (anchor + target)
    
    Args:
        spectrogram: Spectrogram in dB
        frequencies: Frequency axis
        times: Time axis
        peaks: List of peaks
        num_pairs: Number of pairs to show
        title: Plot title
        ax: Matplotlib axes
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    # Background spectrogram
    ax.pcolormesh(times, frequencies, spectrogram, 
                  shading='gouraud', cmap='gray_r', alpha=0.3)
    
    # Plot all peaks
    peak_times = [times[min(t, len(times)-1)] for f, t in peaks]
    peak_freqs = [frequencies[min(f, len(frequencies)-1)] for f, t in peaks]
    ax.scatter(peak_times, peak_freqs, c='#457B9D', s=15, alpha=0.5, marker='o')
    
    # Draw some hash pair connections
    colors = plt.cm.Set2(np.linspace(0, 1, num_pairs))
    pairs_drawn = 0
    
    for i, (f1, t1) in enumerate(peaks[:min(50, len(peaks))]):
        if pairs_drawn >= num_pairs:
            break
        
        for j in range(i + 1, min(i + 20, len(peaks))):
            if pairs_drawn >= num_pairs:
                break
            
            f2, t2 = peaks[j]
            delta_t = t2 - t1
            
            if 5 <= delta_t <= 50:  # Within target zone
                t1_sec = times[min(t1, len(times)-1)]
                t2_sec = times[min(t2, len(times)-1)]
                f1_hz = frequencies[min(f1, len(frequencies)-1)]
                f2_hz = frequencies[min(f2, len(frequencies)-1)]
                
                # Draw anchor (larger)
                ax.scatter([t1_sec], [f1_hz], c=[colors[pairs_drawn]], 
                          s=80, marker='s', edgecolors='black', zorder=10)
                # Draw target
                ax.scatter([t2_sec], [f2_hz], c=[colors[pairs_drawn]], 
                          s=50, marker='o', edgecolors='black', zorder=10)
                # Draw connection
                ax.plot([t1_sec, t2_sec], [f1_hz, f2_hz], 
                       c=colors[pairs_drawn], linewidth=1.5, alpha=0.7)
                
                pairs_drawn += 1
                break
    
    ax.set_ylabel('Frequency (Hz)')
    ax.set_xlabel('Time (seconds)')
    ax.set_title(title + f"\n(Showing {pairs_drawn} anchor-target pairs)")
    ax.set_ylim([0, 8000])
    
    return ax


def plot_match_histogram(match_result: MatchResult,
                         title: str = "Time Offset Histogram",
                         ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot the time offset histogram for a match
    
    A successful match shows a clear peak at a consistent offset.
    
    Args:
        match_result: Match result containing offset histogram
        title: Plot title
        ax: Matplotlib axes
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    
    histogram = match_result.offset_histogram
    offsets = list(histogram.keys())
    counts = list(histogram.values())
    
    ax.bar(offsets, counts, color='#2E86AB', alpha=0.7, width=1.0)
    
    # Highlight the peak
    peak_offset = max(histogram, key=histogram.get)
    peak_count = histogram[peak_offset]
    ax.bar([peak_offset], [peak_count], color='#E63946', alpha=0.9, width=1.0,
           label=f'Peak: offset={peak_offset}, count={peak_count}')
    
    ax.set_xlabel('Time Offset (frames)')
    ax.set_ylabel('Match Count')
    ax.set_title(f"{title}\nSong: {match_result.song_info.filename}, Confidence: {match_result.confidence:.3f}")
    ax.legend()
    
    return ax


def plot_accuracy_vs_snr(snr_values: List[float],
                         accuracies: Dict[str, List[float]],
                         title: str = "Recognition Accuracy vs SNR",
                         ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot accuracy vs SNR for different noise types
    
    Args:
        snr_values: List of SNR values tested
        accuracies: Dict mapping noise type to list of accuracies
        title: Plot title
        ax: Matplotlib axes
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {'white_noise': '#E63946', 'pink_noise': '#F4A261', 
              'cafe': '#2A9D8F', 'street': '#264653', 'phone': '#9B5DE5',
              'none': '#457B9D'}
    markers = {'white_noise': 'o', 'pink_noise': 's', 
               'cafe': '^', 'street': 'v', 'phone': 'D', 'none': '*'}
    
    for noise_type, acc_list in accuracies.items():
        color = colors.get(noise_type, '#333333')
        marker = markers.get(noise_type, 'o')
        ax.plot(snr_values, acc_list, marker=marker, linewidth=2, 
                markersize=8, label=noise_type.replace('_', ' ').title(),
                color=color)
    
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Recognition Accuracy')
    ax.set_title(title)
    ax.set_ylim([0, 1.05])
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_accuracy_vs_duration(durations: List[float],
                              accuracies: List[float],
                              title: str = "Recognition Accuracy vs Query Duration",
                              ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot accuracy vs query segment duration
    
    Args:
        durations: List of query durations tested
        accuracies: Corresponding accuracies
        title: Plot title
        ax: Matplotlib axes
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(durations, accuracies, marker='o', linewidth=2, 
            markersize=10, color='#2E86AB')
    ax.fill_between(durations, accuracies, alpha=0.2, color='#2E86AB')
    
    ax.set_xlabel('Query Duration (seconds)')
    ax.set_ylabel('Recognition Accuracy')
    ax.set_title(title)
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_query_speed(categories: List[str],
                     speeds: List[float],
                     title: str = "Average Query Speed",
                     ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot query speed comparison
    
    Args:
        categories: Category labels
        speeds: Query times in milliseconds
        title: Plot title
        ax: Matplotlib axes
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(categories)))
    bars = ax.bar(categories, speeds, color=colors, alpha=0.8)
    
    # Add value labels
    for bar, speed in zip(bars, speeds):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{speed:.1f}ms', ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Condition')
    ax.set_ylabel('Query Time (ms)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='y')
    
    return ax


def create_full_visualization(fingerprinter: AudioFingerprinter,
                              audio_path: str,
                              output_path: str = None,
                              duration: float = 10.0):
    """
    Create comprehensive visualization of fingerprinting process
    
    Args:
        fingerprinter: AudioFingerprinter instance
        audio_path: Path to audio file
        output_path: Path to save figure (optional)
        duration: Duration to visualize
    """
    setup_style()
    
    # Get visualization data
    data = fingerprinter.get_visualization_data(audio_path, duration=duration)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Waveform
    plot_waveform(data['signal'], data['sample_rate'],
                  title='Audio Waveform', ax=axes[0, 0])
    
    # 2. Spectrogram
    plot_spectrogram(data['spectrogram'], data['frequencies'], data['times'],
                     title='Spectrogram (STFT)', ax=axes[0, 1])
    
    # 3. Constellation map
    plot_constellation_map(data['spectrogram'], data['frequencies'], data['times'],
                           data['peaks'], title='Constellation Map (Peaks)',
                           ax=axes[1, 0])
    
    # 4. Hash pairs
    plot_hash_pairs(data['spectrogram'], data['frequencies'], data['times'],
                    data['peaks'], num_pairs=15,
                    title='Hash Pair Formation', ax=axes[1, 1])
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {output_path}")
    
    return fig


def plot_experiment_summary(results: Dict,
                            output_path: str = None):
    """
    Create summary visualization of experiment results
    
    Args:
        results: Dictionary containing experiment results
        output_path: Path to save figure (optional)
    """
    setup_style()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Accuracy vs SNR
    if 'snr_results' in results:
        snr_data = results['snr_results']
        plot_accuracy_vs_snr(snr_data['snr_values'], snr_data['accuracies'],
                            ax=axes[0, 0])
    
    # 2. Accuracy vs Duration
    if 'duration_results' in results:
        dur_data = results['duration_results']
        plot_accuracy_vs_duration(dur_data['durations'], dur_data['accuracies'],
                                  ax=axes[0, 1])
    
    # 3. Query Speed
    if 'speed_results' in results:
        speed_data = results['speed_results']
        plot_query_speed(speed_data['categories'], speed_data['times'],
                        ax=axes[1, 0])
    
    # 4. Overall summary text
    ax = axes[1, 1]
    ax.axis('off')
    
    if 'summary' in results:
        summary = results['summary']
        text = f"""
        ═══════════════════════════════════════
                 EXPERIMENT SUMMARY
        ═══════════════════════════════════════
        
        Database Statistics:
        • Total Songs: {summary.get('total_songs', 'N/A')}
        • Total Fingerprints: {summary.get('total_hashes', 'N/A'):,}
        • Avg Hashes/Song: {summary.get('avg_hashes_per_song', 'N/A'):.0f}
        
        Recognition Performance:
        • Clean Audio Accuracy: {summary.get('clean_accuracy', 'N/A'):.1%}
        • 10dB SNR Accuracy: {summary.get('snr_10_accuracy', 'N/A'):.1%}
        • 5dB SNR Accuracy: {summary.get('snr_5_accuracy', 'N/A'):.1%}
        
        Query Speed:
        • Avg Query Time: {summary.get('avg_query_time', 'N/A'):.1f} ms
        • Database Build Time: {summary.get('build_time', 'N/A'):.1f} s
        
        ═══════════════════════════════════════
        """
        ax.text(0.5, 0.5, text, transform=ax.transAxes, fontsize=12,
                verticalalignment='center', horizontalalignment='center',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved experiment summary to {output_path}")
    
    return fig


"""
Main Experiment Script for Audio Fingerprinting System

This script:
1. Builds the fingerprint database from GTZAN dataset
2. Runs recognition experiments with various noise conditions
3. Measures accuracy and speed
4. Generates visualizations

Usage:
    python experiments/run_experiment.py --data_dir Data/genres_original
"""

import os
import sys
import time
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.audio_fingerprint import AudioFingerprinter, FingerprintConfig
from src.database import FingerprintDatabase
from src.noise import NoiseAugmenter, extract_segment, add_white_noise
from src.visualization import (
    create_full_visualization, 
    plot_experiment_summary,
    plot_accuracy_vs_snr,
    plot_accuracy_vs_duration,
    plot_match_histogram,
    setup_style
)

import matplotlib.pyplot as plt


class ExperimentRunner:
    """
    Runs comprehensive experiments on audio fingerprinting system
    """
    
    def __init__(self, data_dir: str, output_dir: str = "results"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.config = FingerprintConfig()
        self.db = FingerprintDatabase(self.config)
        self.augmenter = NoiseAugmenter(self.config.sample_rate)
        
        self.results = {}
    
    def build_database(self, save_path: str = None) -> float:
        """
        Build fingerprint database from audio files
        
        Returns:
            Build time in seconds
        """
        print("\n" + "="*60)
        print("BUILDING FINGERPRINT DATABASE")
        print("="*60)
        
        start_time = time.time()
        
        count = self.db.build_from_directory(
            str(self.data_dir),
            file_extension=".wav",
            show_progress=True
        )
        
        build_time = time.time() - start_time
        
        print(f"\nDatabase built successfully!")
        print(f"  • Songs indexed: {count}")
        print(f"  • Total fingerprints: {self.db.stats['total_hashes']:,}")
        print(f"  • Unique hashes: {self.db.stats['unique_hashes']:,}")
        print(f"  • Build time: {build_time:.2f}s")
        
        if save_path:
            self.db.save(save_path)
            print(f"  • Database saved to: {save_path}")
        
        return build_time
    
    def load_database(self, path: str):
        """Load existing database"""
        self.db = FingerprintDatabase.load(path)
        print(f"Loaded database with {self.db.stats['total_songs']} songs")
    
    def run_accuracy_experiment(self, 
                                 num_queries: int = 100,
                                 query_duration: float = 3.0,
                                 noise_type: str = 'none',
                                 snr_db: float = None) -> Tuple[float, float]:
        """
        Run accuracy experiment with specific noise condition
        
        Args:
            num_queries: Number of queries to test
            query_duration: Duration of query segments
            noise_type: Type of noise to add
            snr_db: SNR level (if applicable)
        
        Returns:
            Tuple of (accuracy, avg_query_time_ms)
        """
        correct = 0
        query_times = []
        
        # Get list of songs
        songs = list(self.db.song_catalog.values())
        if num_queries > len(songs):
            num_queries = len(songs)
        
        # Randomly select songs for querying
        np.random.seed(42)
        test_indices = np.random.choice(len(songs), num_queries, replace=False)
        
        for idx in test_indices:
            song = songs[idx]
            
            try:
                # Load full audio
                y, sr = self.db.fingerprinter.load_audio(song.filepath)
                
                # Extract random segment
                segment, offset = extract_segment(y, sr, duration=query_duration)
                
                # Apply noise/augmentation
                if noise_type != 'none' and snr_db is not None:
                    segment = self.augmenter.apply(segment, noise_type, snr_db=snr_db)
                elif noise_type == 'phone':
                    segment = self.augmenter.apply(segment, noise_type)
                
                # Query
                start_time = time.time()
                results = self.db.query(audio_signal=segment, top_k=1)
                query_time = (time.time() - start_time) * 1000  # ms
                query_times.append(query_time)
                
                # Check if correct
                if results and results[0].song_id == song.song_id:
                    correct += 1
                    
            except Exception as e:
                print(f"Error processing {song.filename}: {e}")
                continue
        
        accuracy = correct / num_queries
        avg_query_time = np.mean(query_times)
        
        return accuracy, avg_query_time
    
    def experiment_snr_sweep(self, 
                              snr_values: List[float] = None,
                              noise_types: List[str] = None,
                              num_queries: int = 50,
                              query_duration: float = 3.0) -> Dict:
        """
        Sweep through different SNR values and noise types
        
        Args:
            snr_values: List of SNR values to test
            noise_types: List of noise types to test
            num_queries: Queries per condition
            query_duration: Duration of query segments
        
        Returns:
            Results dictionary
        """
        if snr_values is None:
            snr_values = [20, 15, 10, 5, 0, -5]
        if noise_types is None:
            noise_types = ['white_noise', 'pink_noise', 'cafe', 'street']
        
        print("\n" + "="*60)
        print("RUNNING SNR SWEEP EXPERIMENT")
        print("="*60)
        
        results = {
            'snr_values': snr_values,
            'accuracies': {},
            'query_times': {}
        }
        
        # First, test clean (no noise)
        print("\nTesting clean audio...")
        clean_acc, clean_time = self.run_accuracy_experiment(
            num_queries=num_queries,
            query_duration=query_duration,
            noise_type='none'
        )
        results['clean_accuracy'] = clean_acc
        results['clean_query_time'] = clean_time
        print(f"  Clean accuracy: {clean_acc:.1%}, Query time: {clean_time:.1f}ms")
        
        # Test each noise type at each SNR
        for noise_type in noise_types:
            print(f"\nTesting {noise_type}...")
            accuracies = []
            query_times = []
            
            for snr in tqdm(snr_values, desc=f"  {noise_type}"):
                acc, qt = self.run_accuracy_experiment(
                    num_queries=num_queries,
                    query_duration=query_duration,
                    noise_type=noise_type,
                    snr_db=snr
                )
                accuracies.append(acc)
                query_times.append(qt)
            
            results['accuracies'][noise_type] = accuracies
            results['query_times'][noise_type] = query_times
            
            print(f"  Accuracies: {[f'{a:.1%}' for a in accuracies]}")
        
        # Test phone simulation (no SNR parameter)
        print("\nTesting phone recording simulation...")
        phone_acc, phone_time = self.run_accuracy_experiment(
            num_queries=num_queries,
            query_duration=query_duration,
            noise_type='phone'
        )
        results['phone_accuracy'] = phone_acc
        results['phone_query_time'] = phone_time
        print(f"  Phone accuracy: {phone_acc:.1%}")
        
        return results
    
    def experiment_duration_sweep(self,
                                   durations: List[float] = None,
                                   num_queries: int = 50,
                                   noise_type: str = 'none',
                                   snr_db: float = 10) -> Dict:
        """
        Test accuracy with different query durations
        
        Args:
            durations: List of durations to test
            num_queries: Queries per condition
            noise_type: Noise type to apply
            snr_db: SNR level
        
        Returns:
            Results dictionary
        """
        if durations is None:
            durations = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        
        print("\n" + "="*60)
        print("RUNNING DURATION SWEEP EXPERIMENT")
        print("="*60)
        
        results = {
            'durations': durations,
            'accuracies': [],
            'query_times': []
        }
        
        for dur in tqdm(durations, desc="Testing durations"):
            acc, qt = self.run_accuracy_experiment(
                num_queries=num_queries,
                query_duration=dur,
                noise_type=noise_type,
                snr_db=snr_db if noise_type != 'none' else None
            )
            results['accuracies'].append(acc)
            results['query_times'].append(qt)
        
        print(f"\nDurations: {durations}")
        print(f"Accuracies: {[f'{a:.1%}' for a in results['accuracies']]}")
        
        return results
    
    def generate_visualizations(self, sample_song_idx: int = 0):
        """
        Generate visualization figures
        
        Args:
            sample_song_idx: Index of song to use for visualizations
        """
        print("\n" + "="*60)
        print("GENERATING VISUALIZATIONS")
        print("="*60)
        
        setup_style()
        
        songs = list(self.db.song_catalog.values())
        sample_song = songs[sample_song_idx]
        
        # 1. Full fingerprinting process visualization
        print("\n1. Creating fingerprinting process visualization...")
        fig = create_full_visualization(
            self.db.fingerprinter,
            sample_song.filepath,
            output_path=str(self.output_dir / "fingerprinting_process.png"),
            duration=10.0
        )
        plt.close(fig)
        
        # 2. Query match visualization
        print("2. Creating query match visualization...")
        y, sr = self.db.fingerprinter.load_audio(sample_song.filepath)
        segment, _ = extract_segment(y, sr, duration=5.0)
        results = self.db.query(audio_signal=segment, top_k=1)
        
        if results:
            fig, ax = plt.subplots(figsize=(10, 5))
            plot_match_histogram(results[0], 
                                title="Query Match - Time Offset Histogram",
                                ax=ax)
            plt.tight_layout()
            plt.savefig(self.output_dir / "match_histogram.png", dpi=150)
            plt.close(fig)
            print(f"   Match found: {results[0].song_info.filename} (confidence: {results[0].confidence:.3f})")
        
        # 3. Noisy query comparison
        print("3. Creating noisy vs clean comparison...")
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Clean segment spectrogram
        clean_data = self.db.fingerprinter.get_visualization_data(
            sample_song.filepath, duration=5.0, offset=5.0
        )
        axes[0, 0].pcolormesh(clean_data['times'], clean_data['frequencies'],
                              clean_data['spectrogram'], shading='gouraud', cmap='magma')
        axes[0, 0].set_title("Clean Audio Spectrogram")
        axes[0, 0].set_ylabel("Frequency (Hz)")
        axes[0, 0].set_ylim([0, 8000])
        
        # Clean peaks
        peak_times = [clean_data['times'][min(t, len(clean_data['times'])-1)] 
                      for f, t in clean_data['peaks']]
        peak_freqs = [clean_data['frequencies'][min(f, len(clean_data['frequencies'])-1)] 
                      for f, t in clean_data['peaks']]
        axes[0, 1].scatter(peak_times, peak_freqs, c='#E63946', s=5, alpha=0.7)
        axes[0, 1].set_title(f"Clean Audio Peaks ({len(clean_data['peaks'])} points)")
        axes[0, 1].set_ylabel("Frequency (Hz)")
        axes[0, 1].set_ylim([0, 8000])
        axes[0, 1].set_xlim([0, max(peak_times) if peak_times else 5])
        
        # Noisy segment
        y_segment = clean_data['signal']
        y_noisy = add_white_noise(y_segment, snr_db=5)
        noisy_spec, noisy_freqs, noisy_times = self.db.fingerprinter.compute_spectrogram(y_noisy)
        noisy_peaks = self.db.fingerprinter.find_peaks(noisy_spec)
        
        axes[1, 0].pcolormesh(noisy_times, noisy_freqs, noisy_spec, 
                              shading='gouraud', cmap='magma')
        axes[1, 0].set_title("Noisy Audio Spectrogram (SNR=5dB)")
        axes[1, 0].set_xlabel("Time (s)")
        axes[1, 0].set_ylabel("Frequency (Hz)")
        axes[1, 0].set_ylim([0, 8000])
        
        # Noisy peaks
        noisy_peak_times = [noisy_times[min(t, len(noisy_times)-1)] 
                           for f, t in noisy_peaks]
        noisy_peak_freqs = [noisy_freqs[min(f, len(noisy_freqs)-1)] 
                           for f, t in noisy_peaks]
        axes[1, 1].scatter(noisy_peak_times, noisy_peak_freqs, c='#E63946', s=5, alpha=0.7)
        axes[1, 1].set_title(f"Noisy Audio Peaks ({len(noisy_peaks)} points)")
        axes[1, 1].set_xlabel("Time (s)")
        axes[1, 1].set_ylabel("Frequency (Hz)")
        axes[1, 1].set_ylim([0, 8000])
        axes[1, 1].set_xlim([0, max(noisy_peak_times) if noisy_peak_times else 5])
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "clean_vs_noisy.png", dpi=150)
        plt.close(fig)
        
        print(f"   Visualizations saved to {self.output_dir}")
    
    def run_full_experiment(self, 
                            num_queries: int = 50,
                            save_db: bool = True) -> Dict:
        """
        Run complete experiment suite
        
        Args:
            num_queries: Number of queries per test condition
            save_db: Whether to save the database
        
        Returns:
            Complete results dictionary
        """
        print("\n" + "="*60)
        print("AUDIO FINGERPRINTING EXPERIMENT")
        print("Shazam Algorithm Implementation")
        print("="*60)
        
        # 1. Build database
        db_path = str(self.output_dir / "fingerprint_db.pkl") if save_db else None
        build_time = self.build_database(save_path=db_path)
        
        # 2. Run SNR sweep
        snr_results = self.experiment_snr_sweep(
            snr_values=[20, 15, 10, 5, 0],
            noise_types=['white_noise', 'cafe'],
            num_queries=num_queries,
            query_duration=3.0
        )
        
        # 3. Run duration sweep
        duration_results = self.experiment_duration_sweep(
            durations=[1.0, 2.0, 3.0, 5.0, 10.0],
            num_queries=num_queries,
            noise_type='white_noise',
            snr_db=10
        )
        
        # 4. Generate visualizations
        self.generate_visualizations()
        
        # 5. Compile results
        self.results = {
            'snr_results': snr_results,
            'duration_results': duration_results,
            'summary': {
                'total_songs': self.db.stats['total_songs'],
                'total_hashes': self.db.stats['total_hashes'],
                'avg_hashes_per_song': self.db.stats['avg_hashes_per_song'],
                'clean_accuracy': snr_results['clean_accuracy'],
                'snr_10_accuracy': snr_results['accuracies']['white_noise'][2] if len(snr_results['accuracies'].get('white_noise', [])) > 2 else 0,
                'snr_5_accuracy': snr_results['accuracies']['white_noise'][3] if len(snr_results['accuracies'].get('white_noise', [])) > 3 else 0,
                'avg_query_time': snr_results['clean_query_time'],
                'build_time': build_time
            },
            'speed_results': {
                'categories': ['Clean', '10dB SNR', '5dB SNR', 'Phone'],
                'times': [
                    snr_results['clean_query_time'],
                    snr_results['query_times'].get('white_noise', [0, 0, 0])[2] if len(snr_results['query_times'].get('white_noise', [])) > 2 else 0,
                    snr_results['query_times'].get('white_noise', [0, 0, 0, 0])[3] if len(snr_results['query_times'].get('white_noise', [])) > 3 else 0,
                    snr_results['phone_query_time']
                ]
            }
        }
        
        # 6. Plot summary
        fig = plot_experiment_summary(self.results, 
                                      output_path=str(self.output_dir / "experiment_summary.png"))
        plt.close(fig)
        
        # 7. Save results JSON
        results_json = {
            'summary': self.results['summary'],
            'snr_results': {
                'snr_values': snr_results['snr_values'],
                'clean_accuracy': snr_results['clean_accuracy'],
                'accuracies': snr_results['accuracies'],
                'phone_accuracy': snr_results['phone_accuracy']
            },
            'duration_results': {
                'durations': duration_results['durations'],
                'accuracies': duration_results['accuracies']
            }
        }
        
        with open(self.output_dir / "results.json", 'w') as f:
            json.dump(results_json, f, indent=2)
        
        # Print summary
        print("\n" + "="*60)
        print("EXPERIMENT COMPLETE")
        print("="*60)
        print(f"\nResults saved to: {self.output_dir}")
        print("\nFiles generated:")
        print("  • fingerprint_db.pkl - Fingerprint database")
        print("  • fingerprinting_process.png - Algorithm visualization")
        print("  • match_histogram.png - Match offset histogram")
        print("  • clean_vs_noisy.png - Clean vs noisy comparison")
        print("  • experiment_summary.png - Results summary")
        print("  • results.json - Numerical results")
        
        return self.results


def main():
    parser = argparse.ArgumentParser(description="Audio Fingerprinting Experiment")
    parser.add_argument("--data_dir", type=str, default="Data/genres_original",
                        help="Path to audio data directory")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Output directory for results")
    parser.add_argument("--num_queries", type=int, default=50,
                        help="Number of queries per test condition")
    parser.add_argument("--load_db", type=str, default=None,
                        help="Path to existing database to load")
    
    args = parser.parse_args()
    
    runner = ExperimentRunner(args.data_dir, args.output_dir)
    
    if args.load_db:
        runner.load_database(args.load_db)
    
    results = runner.run_full_experiment(num_queries=args.num_queries)
    
    return results


if __name__ == "__main__":
    main()


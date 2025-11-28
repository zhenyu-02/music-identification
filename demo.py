#!/usr/bin/env python3
"""
Quick Demo Script for Audio Fingerprinting System

This script demonstrates the core functionality:
1. Build a fingerprint database from a subset of songs
2. Query with clean and noisy audio
3. Show matching results
4. Save audio samples for comparison

Usage:
    python demo.py
"""

import os
import sys
import time
import numpy as np
import soundfile as sf

# Setup path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.audio_fingerprint import AudioFingerprinter, FingerprintConfig
from src.database import FingerprintDatabase
from src.noise import (
    add_white_noise, 
    add_pink_noise,
    simulate_phone_recording, 
    simulate_environment_noise,
    extract_segment
)


def save_audio_samples(db, output_dir="results/audio_samples"):
    """
    Save audio samples with different noise conditions for comparison
    
    Args:
        db: FingerprintDatabase instance
        output_dir: Directory to save audio samples
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("GENERATING AUDIO SAMPLES FOR COMPARISON")
    print("="*60)
    
    # Pick 3 songs from different genres
    songs = list(db.song_catalog.values())
    sample_songs = []
    seen_genres = set()
    
    for song in songs:
        if song.genre not in seen_genres:
            sample_songs.append(song)
            seen_genres.add(song.genre)
        if len(sample_songs) >= 3:
            break
    
    sr = db.fingerprinter.config.sample_rate
    
    for song in sample_songs:
        print(f"\n📀 Processing: {song.filename} ({song.genre})")
        
        # Load audio and extract 5-second segment
        y, _ = db.fingerprinter.load_audio(song.filepath)
        segment, offset = extract_segment(y, sr, duration=5.0, offset=5.0)
        
        # Create song-specific folder
        song_dir = os.path.join(output_dir, f"{song.genre}_{song.filename.replace('.wav', '')}")
        os.makedirs(song_dir, exist_ok=True)
        
        # 1. Save clean segment
        clean_path = os.path.join(song_dir, "1_clean.wav")
        sf.write(clean_path, segment, sr)
        print(f"   ✓ Clean audio saved")
        
        # 2. Save with white noise at different SNR levels
        for snr in [20, 10, 5, 0]:
            noisy = add_white_noise(segment, snr_db=snr)
            noisy_path = os.path.join(song_dir, f"2_white_noise_SNR{snr}dB.wav")
            sf.write(noisy_path, noisy, sr)
        print(f"   ✓ White noise variants saved (SNR: 20, 10, 5, 0 dB)")
        
        # 3. Save with pink noise
        pink_noisy = add_pink_noise(segment, snr_db=10)
        pink_path = os.path.join(song_dir, "3_pink_noise_SNR10dB.wav")
        sf.write(pink_path, pink_noisy, sr)
        print(f"   ✓ Pink noise variant saved")
        
        # 4. Save with cafe noise
        cafe_noisy = simulate_environment_noise(segment, sr, snr_db=10, noise_type='cafe')
        cafe_path = os.path.join(song_dir, "4_cafe_noise_SNR10dB.wav")
        sf.write(cafe_path, cafe_noisy, sr)
        print(f"   ✓ Cafe noise variant saved")
        
        # 5. Save with street noise
        street_noisy = simulate_environment_noise(segment, sr, snr_db=10, noise_type='street')
        street_path = os.path.join(song_dir, "5_street_noise_SNR10dB.wav")
        sf.write(street_path, street_noisy, sr)
        print(f"   ✓ Street noise variant saved")
        
        # 6. Save phone recording simulation
        phone_sim = simulate_phone_recording(segment, sr)
        phone_path = os.path.join(song_dir, "6_phone_recording.wav")
        sf.write(phone_path, phone_sim, sr)
        print(f"   ✓ Phone recording simulation saved")
        
        # 7. Save combined: phone + noise
        phone_noisy = add_white_noise(phone_sim, snr_db=10)
        combined_path = os.path.join(song_dir, "7_phone_with_noise_SNR10dB.wav")
        sf.write(combined_path, phone_noisy, sr)
        print(f"   ✓ Phone + noise combined saved")
    
    print(f"\n✅ All audio samples saved to: {output_dir}")
    print("\nFolder structure:")
    for song in sample_songs:
        song_dir_name = f"{song.genre}_{song.filename.replace('.wav', '')}"
        print(f"  📁 {song_dir_name}/")
        print(f"      ├── 1_clean.wav")
        print(f"      ├── 2_white_noise_SNR20dB.wav")
        print(f"      ├── 2_white_noise_SNR10dB.wav")
        print(f"      ├── 2_white_noise_SNR5dB.wav")
        print(f"      ├── 2_white_noise_SNR0dB.wav")
        print(f"      ├── 3_pink_noise_SNR10dB.wav")
        print(f"      ├── 4_cafe_noise_SNR10dB.wav")
        print(f"      ├── 5_street_noise_SNR10dB.wav")
        print(f"      ├── 6_phone_recording.wav")
        print(f"      └── 7_phone_with_noise_SNR10dB.wav")
    
    return output_dir


def test_with_samples(db, sample_dir):
    """
    Test recognition with the saved audio samples
    
    Args:
        db: FingerprintDatabase instance
        sample_dir: Directory containing audio samples
    """
    print("\n" + "="*60)
    print("TESTING RECOGNITION WITH SAVED SAMPLES")
    print("="*60)
    
    # Find all sample folders
    for genre_folder in sorted(os.listdir(sample_dir)):
        folder_path = os.path.join(sample_dir, genre_folder)
        if not os.path.isdir(folder_path):
            continue
        
        print(f"\n🎵 Testing: {genre_folder}")
        print("-" * 50)
        
        # Test each audio file
        for audio_file in sorted(os.listdir(folder_path)):
            if not audio_file.endswith('.wav'):
                continue
            
            audio_path = os.path.join(folder_path, audio_file)
            
            # Load and query
            y, sr = db.fingerprinter.load_audio(audio_path)
            
            start = time.time()
            results = db.query(audio_signal=y, top_k=1)
            query_time = (time.time() - start) * 1000
            
            if results:
                top = results[0]
                # Check if correct (folder name contains the original filename)
                original_name = genre_folder.split('_', 1)[1] if '_' in genre_folder else genre_folder
                is_correct = original_name in top.song_info.filename.replace('.wav', '')
                status = "✓" if is_correct else "✗"
                print(f"   {status} {audio_file:40s} → {top.song_info.filename} (conf: {top.confidence:.3f}, {query_time:.0f}ms)")
            else:
                print(f"   ✗ {audio_file:40s} → No match found")


def main():
    print("="*60)
    print("Audio Fingerprinting Demo")
    print("="*60)
    
    # Configuration
    data_dir = "Data/genres_original"
    
    # Initialize
    config = FingerprintConfig()
    db = FingerprintDatabase(config)
    
    # Build database from a subset (first 10 songs per genre for speed)
    print("\n1. Building fingerprint database...")
    print("   (Using subset for quick demo)")
    
    genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 
              'jazz', 'metal', 'pop', 'reggae', 'rock']
    
    songs_per_genre = 10  # Reduce for faster demo
    song_count = 0
    
    start_time = time.time()
    
    for genre in genres:
        genre_path = os.path.join(data_dir, genre)
        if not os.path.exists(genre_path):
            continue
            
        files = sorted([f for f in os.listdir(genre_path) if f.endswith('.wav')])[:songs_per_genre]
        
        for filename in files:
            filepath = os.path.join(genre_path, filename)
            try:
                db.add_song(filepath, genre)
                song_count += 1
            except Exception as e:
                print(f"   Error: {e}")
    
    build_time = time.time() - start_time
    
    print(f"\n   Database Statistics:")
    print(f"   • Songs indexed: {song_count}")
    print(f"   • Total fingerprints: {db.stats['total_hashes']:,}")
    print(f"   • Unique hashes: {db.stats['unique_hashes']:,}")
    print(f"   • Build time: {build_time:.2f}s")
    
    # Test queries
    print("\n2. Testing Recognition...")
    
    # Pick a random song from database
    songs = list(db.song_catalog.values())
    test_song = songs[np.random.randint(0, len(songs))]
    
    print(f"\n   Test song: {test_song.filename} ({test_song.genre})")
    
    # Load audio
    y, sr = db.fingerprinter.load_audio(test_song.filepath)
    
    # Extract 3-second segment from middle
    segment, offset = extract_segment(y, sr, duration=3.0, offset=10.0)
    
    # Test 1: Clean audio
    print("\n   Test A: Clean audio query (3 seconds)")
    start = time.time()
    results = db.query(audio_signal=segment, top_k=3)
    query_time = (time.time() - start) * 1000
    
    if results:
        top_result = results[0]
        is_correct = top_result.song_id == test_song.song_id
        print(f"   • Top match: {top_result.song_info.filename}")
        print(f"   • Confidence: {top_result.confidence:.4f}")
        print(f"   • Correct: {'✓ YES' if is_correct else '✗ NO'}")
        print(f"   • Query time: {query_time:.1f}ms")
    
    # Test 2: Noisy audio (10dB SNR)
    print("\n   Test B: Noisy audio query (SNR=10dB)")
    segment_noisy = add_white_noise(segment, snr_db=10)
    
    start = time.time()
    results = db.query(audio_signal=segment_noisy, top_k=3)
    query_time = (time.time() - start) * 1000
    
    if results:
        top_result = results[0]
        is_correct = top_result.song_id == test_song.song_id
        print(f"   • Top match: {top_result.song_info.filename}")
        print(f"   • Confidence: {top_result.confidence:.4f}")
        print(f"   • Correct: {'✓ YES' if is_correct else '✗ NO'}")
        print(f"   • Query time: {query_time:.1f}ms")
    
    # Test 3: Very noisy audio (5dB SNR)
    print("\n   Test C: Very noisy audio query (SNR=5dB)")
    segment_very_noisy = add_white_noise(segment, snr_db=5)
    
    start = time.time()
    results = db.query(audio_signal=segment_very_noisy, top_k=3)
    query_time = (time.time() - start) * 1000
    
    if results:
        top_result = results[0]
        is_correct = top_result.song_id == test_song.song_id
        print(f"   • Top match: {top_result.song_info.filename}")
        print(f"   • Confidence: {top_result.confidence:.4f}")
        print(f"   • Correct: {'✓ YES' if is_correct else '✗ NO'}")
        print(f"   • Query time: {query_time:.1f}ms")
    
    # Test 4: Phone recording simulation
    print("\n   Test D: Phone recording simulation")
    segment_phone = simulate_phone_recording(segment, sr)
    
    start = time.time()
    results = db.query(audio_signal=segment_phone, top_k=3)
    query_time = (time.time() - start) * 1000
    
    if results:
        top_result = results[0]
        is_correct = top_result.song_id == test_song.song_id
        print(f"   • Top match: {top_result.song_info.filename}")
        print(f"   • Confidence: {top_result.confidence:.4f}")
        print(f"   • Correct: {'✓ YES' if is_correct else '✗ NO'}")
        print(f"   • Query time: {query_time:.1f}ms")
    
    # Quick accuracy test
    print("\n3. Quick Accuracy Test (20 random queries)...")
    
    test_cases = [
        ('Clean', None, None),
        ('SNR=10dB', 'white_noise', 10),
        ('SNR=5dB', 'white_noise', 5),
    ]
    
    for name, noise_type, snr in test_cases:
        correct = 0
        total = 20
        
        for _ in range(total):
            # Random song
            test_song = songs[np.random.randint(0, len(songs))]
            
            # Load and extract segment
            y, sr = db.fingerprinter.load_audio(test_song.filepath)
            segment, _ = extract_segment(y, sr, duration=3.0)
            
            # Add noise if specified
            if noise_type:
                segment = add_white_noise(segment, snr_db=snr)
            
            # Query
            results = db.query(audio_signal=segment, top_k=1)
            
            if results and results[0].song_id == test_song.song_id:
                correct += 1
        
        accuracy = correct / total
        print(f"   • {name}: {accuracy:.0%} accuracy ({correct}/{total})")
    
    # ========== NEW: Save audio samples for comparison ==========
    sample_dir = save_audio_samples(db)
    
    # Test recognition with saved samples
    test_with_samples(db, sample_dir)
    
    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)
    print("\n🎧 Audio samples for comparison are saved in:")
    print(f"   {sample_dir}/")
    print("\n   You can listen to these files to hear the difference between:")
    print("   • Clean audio vs various noise levels")
    print("   • White noise vs pink noise vs environmental noise")
    print("   • Phone recording simulation")
    print("\nTo run full experiments with visualizations:")
    print("  python experiments/run_experiment.py --data_dir Data/genres_original")


if __name__ == "__main__":
    main()

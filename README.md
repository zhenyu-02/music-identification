# Audio Fingerprinting System (Shazam Algorithm)

A Python implementation of the Shazam-like audio fingerprinting algorithm for music identification.

## Overview

This project implements the core components of audio fingerprinting:
- **STFT**: Short-Time Fourier Transform for time-frequency analysis
- **Constellation Map**: Peak detection for robust feature extraction  
- **Combinatorial Hashing**: Efficient fingerprint generation and matching
- **Temporal Alignment**: Histogram-based verification for accurate identification

## Project Structure

```
├── src/                        # Core algorithm modules
│   ├── audio_fingerprint.py    # STFT, peak detection, hash generation
│   ├── database.py             # Fingerprint database and matching
│   ├── noise.py                # Noise augmentation utilities
│   └── visualization.py        # Plotting functions
├── experiments/
│   └── run_experiment.py       # Full experiment with visualizations
├── demo.py                     # Quick demo script
├── requirements.txt            # Python dependencies
├── report.tex                  # LaTeX report
└── results/                    # Experiment outputs
    ├── fingerprint_db.pkl      # Saved fingerprint database
    ├── results.json            # Numerical results
    ├── *.png                   # Visualization figures
    └── audio_samples/          # Audio samples with different noise
```

## Requirements

- Python 3.8+
- Libraries: librosa, numpy, scipy, matplotlib, soundfile, tqdm

Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

We use the **GTZAN** dataset (1000 songs × 30 seconds, 10 genres).

### Download Options

**Option 1: Kaggle**
```bash
# Install kaggle CLI first, then:
kaggle datasets download -d andradaolteanu/gtzan-dataset-music-genre-classification
unzip gtzan-dataset-music-genre-classification.zip -d Data/
```

**Option 2: Direct Download**

Download from: https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification

Extract to `Data/genres_original/` folder with structure:
```
Data/genres_original/
├── blues/
│   ├── blues.00000.wav
│   └── ...
├── classical/
├── country/
└── ... (10 genres total)
```

## Usage

### Quick Demo

Runs on a subset of 100 songs for quick testing:

```bash
python demo.py
```

This will:
1. Build a small fingerprint database
2. Test recognition with clean and noisy queries
3. Save audio samples with different noise types to `results/audio_samples/`

### Full Experiment

Runs complete evaluation on all 1000 songs:

```bash
python experiments/run_experiment.py --data_dir Data/genres_original --num_queries 50
```

Options:
- `--data_dir`: Path to audio files (default: `Data/genres_original`)
- `--output_dir`: Results directory (default: `results`)
- `--num_queries`: Queries per test condition (default: 50)
- `--load_db`: Load existing database instead of rebuilding

### Using the API

```python
from src.database import FingerprintDatabase

# Build database
db = FingerprintDatabase()
db.build_from_directory("Data/genres_original")

# Query with audio file
results = db.query(audio_path="query.wav", top_k=5)
print(f"Match: {results[0].song_info.filename}")
print(f"Confidence: {results[0].confidence:.3f}")

# Save/load database
db.save("fingerprint_db.pkl")
db = FingerprintDatabase.load("fingerprint_db.pkl")
```

## Results

| Metric | Value |
|--------|-------|
| Clean Audio Accuracy | 96.7% |
| 5dB SNR Accuracy | 96.7% |
| Average Query Time | 25 ms |

See `results/` folder for detailed figures and data.

## References

- Wang, A. (2003). "An Industrial Strength Audio Search Algorithm." ISMIR.
- Tzanetakis, G., & Cook, P. (2002). "Musical Genre Classification of Audio Signals." IEEE TSAP.


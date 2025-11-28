"""
Fingerprint Database and Matching Engine

This module handles:
1. Storing fingerprint hashes in a hash table
2. Query matching with temporal alignment verification
3. Histogram-based scoring for match confidence
"""

import os
import pickle
from collections import defaultdict
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import numpy as np
from tqdm import tqdm

from .audio_fingerprint import AudioFingerprinter, FingerprintConfig


@dataclass
class SongInfo:
    """Information about a song in the database"""
    song_id: int
    filename: str
    genre: str
    filepath: str


@dataclass
class MatchResult:
    """Result of a query match"""
    song_id: int
    song_info: SongInfo
    confidence: float      # Match confidence score
    num_matches: int       # Number of matching hashes
    offset_histogram: Dict[int, int]  # Time offset distribution


class FingerprintDatabase:
    """
    Hash table-based fingerprint database
    
    Structure:
    - hash_table: {hash_key: [(song_id, time_offset), ...]}
    - song_catalog: {song_id: SongInfo}
    
    Matching Algorithm:
    1. Look up query hashes in hash table
    2. For each match, compute time offset: ΔT = db_time - query_time
    3. Build histogram of offsets per song
    4. Song with highest histogram peak is the match
    """
    
    def __init__(self, config: Optional[FingerprintConfig] = None):
        self.config = config or FingerprintConfig()
        self.fingerprinter = AudioFingerprinter(self.config)
        self.hash_table: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.song_catalog: Dict[int, SongInfo] = {}
        self.next_song_id = 0
        self._stats = {
            'total_hashes': 0,
            'total_songs': 0
        }
    
    def add_song(self, audio_path: str, genre: str = "unknown") -> int:
        """
        Add a song to the database
        
        Args:
            audio_path: Path to audio file
            genre: Genre label
        
        Returns:
            Assigned song ID
        """
        song_id = self.next_song_id
        self.next_song_id += 1
        
        # Store song info
        filename = os.path.basename(audio_path)
        self.song_catalog[song_id] = SongInfo(
            song_id=song_id,
            filename=filename,
            genre=genre,
            filepath=audio_path
        )
        
        # Generate fingerprints
        hashes = self.fingerprinter.fingerprint_audio(audio_path, song_id)
        
        # Add to hash table
        for hash_key, sid, time_offset in hashes:
            self.hash_table[hash_key].append((sid, time_offset))
        
        self._stats['total_hashes'] += len(hashes)
        self._stats['total_songs'] += 1
        
        return song_id
    
    def build_from_directory(self, data_dir: str, 
                             file_extension: str = ".wav",
                             show_progress: bool = True) -> int:
        """
        Build database from a directory of audio files organized by genre
        
        Expected structure:
        data_dir/
            genre1/
                song1.wav
                song2.wav
            genre2/
                ...
        
        Args:
            data_dir: Root directory containing genre folders
            file_extension: Audio file extension to look for
            show_progress: Whether to show progress bar
        
        Returns:
            Number of songs added
        """
        count = 0
        
        # Collect all files first
        files_to_process = []
        for genre in os.listdir(data_dir):
            genre_path = os.path.join(data_dir, genre)
            if not os.path.isdir(genre_path):
                continue
            
            for filename in os.listdir(genre_path):
                if filename.endswith(file_extension):
                    filepath = os.path.join(genre_path, filename)
                    files_to_process.append((filepath, genre))
        
        # Process files
        iterator = tqdm(files_to_process, desc="Building database") if show_progress else files_to_process
        
        for filepath, genre in iterator:
            try:
                self.add_song(filepath, genre)
                count += 1
            except Exception as e:
                print(f"Error processing {filepath}: {e}")
        
        return count
    
    def query(self, audio_path: str = None, 
              audio_signal: np.ndarray = None,
              duration: float = None,
              offset: float = 0.0,
              top_k: int = 5) -> List[MatchResult]:
        """
        Query the database with an audio sample
        
        Matching Process:
        1. Fingerprint the query audio
        2. Look up each hash in the database
        3. For matches, compute time offset: ΔT = db_time - query_time
        4. Build histogram of offsets for each song
        5. The song with highest peak in offset histogram is the match
        
        Args:
            audio_path: Path to query audio file
            audio_signal: Or directly provide audio signal
            duration: Duration to use (seconds)
            offset: Start offset in file
            top_k: Return top K matches
        
        Returns:
            List of MatchResult sorted by confidence
        """
        # Get query fingerprints
        if audio_signal is not None:
            query_hashes = self.fingerprinter.fingerprint_signal(audio_signal)
        else:
            y, sr = self.fingerprinter.load_audio(audio_path, duration=duration, offset=offset)
            query_hashes = self.fingerprinter.fingerprint_signal(y)
        
        if not query_hashes:
            return []
        
        # Match hashes and build offset histograms
        # offset_histograms[song_id][offset] = count
        offset_histograms: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        
        for hash_key, _, query_time in query_hashes:
            if hash_key in self.hash_table:
                for song_id, db_time in self.hash_table[hash_key]:
                    # Time alignment offset
                    delta_t = db_time - query_time
                    offset_histograms[song_id][delta_t] += 1
        
        # Score each song by its histogram peak
        results = []
        for song_id, histogram in offset_histograms.items():
            if not histogram:
                continue
            
            # Find peak (mode) of offset histogram
            peak_count = max(histogram.values())
            total_matches = sum(histogram.values())
            
            # Confidence: peak count normalized by query hash count
            confidence = peak_count / len(query_hashes)
            
            results.append(MatchResult(
                song_id=song_id,
                song_info=self.song_catalog[song_id],
                confidence=confidence,
                num_matches=total_matches,
                offset_histogram=dict(histogram)
            ))
        
        # Sort by confidence
        results.sort(key=lambda x: x.confidence, reverse=True)
        
        return results[:top_k]
    
    def save(self, filepath: str):
        """Save database to file"""
        data = {
            'hash_table': dict(self.hash_table),
            'song_catalog': self.song_catalog,
            'next_song_id': self.next_song_id,
            'config': self.config,
            'stats': self._stats
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'FingerprintDatabase':
        """Load database from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        db = cls(config=data.get('config'))
        db.hash_table = defaultdict(list, data['hash_table'])
        db.song_catalog = data['song_catalog']
        db.next_song_id = data['next_song_id']
        db._stats = data.get('stats', {'total_hashes': 0, 'total_songs': 0})
        
        return db
    
    @property
    def stats(self) -> Dict:
        """Get database statistics"""
        return {
            **self._stats,
            'unique_hashes': len(self.hash_table),
            'avg_hashes_per_song': self._stats['total_hashes'] / max(1, self._stats['total_songs'])
        }


"""Complete audio preprocessing pipeline"""
import numpy as np
import librosa
from pathlib import Path
from typing import Dict, Optional
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.audio_io import AudioIO
from src.utils.logger import setup_logger
from .noise_reducer import NoiseReducer
from .normalizer import AudioNormalizer
from .vad_processor import VADProcessor

class AudioPreprocessingPipeline:
    """Complete preprocessing pipeline for classroom audio"""
    
    def __init__(self, config):
        """
        Args:
            config: Config object with preprocessing parameters
        """
        self.config = config
        self.logger = setup_logger('preprocessing')
        
        # Initialize components
        self.noise_reducer = NoiseReducer(
            stationary=config.get('noise_reduction.stationary', False),
            prop_decrease=config.get('noise_reduction.prop_decrease', 0.8)
        )
        
        self.normalizer = AudioNormalizer(
            method=config.get('normalization.method', 'peak'),
            target_level=config.get('normalization.target_level', 0.95)
        )
        
        self.vad = VADProcessor(
            aggressiveness=config.get('vad.aggressiveness', 2),
            frame_duration_ms=config.get('vad.frame_duration_ms', 30)
        )
        
        self.target_sr = config.get('audio.target_sample_rate', 16000)
    
    def process(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        return_stats: bool = True
    ) -> Dict:
        """
        Process audio file through complete pipeline
        
        Args:
            input_path: Input audio file
            output_path: Output file path (optional)
            return_stats: Return processing statistics
        
        Returns:
            Dictionary with processed audio and stats
        """
        self.logger.info("=" * 80)
        self.logger.info(f"Processing: {input_path}")
        self.logger.info("=" * 80)
        
        # 1. Load audio
        self.logger.info("[1/6] Loading audio...")
        audio, sr = AudioIO.load(input_path, sr=None)
        duration_original = len(audio) / sr
        self.logger.info(f"  Loaded: {duration_original:.2f}s @ {sr}Hz")
        
        # 2. Initial trim
        if self.config.get('trimming.enabled', True):
            self.logger.info("[2/6] Trimming silence...")
            audio, _ = librosa.effects.trim(
                audio,
                top_db=self.config.get('trimming.top_db', 30)
            )
            duration_trimmed = len(audio) / sr
            self.logger.info(f"  Trimmed: {duration_original - duration_trimmed:.2f}s removed")
        
        # 3. Noise reduction
        if self.config.get('noise_reduction.enabled', True):
            self.logger.info("[3/6] Reducing noise...")
            audio, snr_improvement = self.noise_reducer.reduce(audio, sr)
            self.logger.info(f"  SNR improved: ~{snr_improvement:.1f}dB")
        
        # 4. Normalization
        if self.config.get('normalization.enabled', True):
            self.logger.info("[4/6] Normalizing...")
            audio = self.normalizer.normalize(audio)
            self.logger.info(f"  Normalized: peak={np.max(np.abs(audio)):.3f}")
        
        # 5. Resampling
        if self.config.get('resampling.enabled', True) and sr != self.target_sr:
            self.logger.info("[5/6] Resampling...")
            audio = self.normalizer.resample(audio, sr, self.target_sr)
            self.logger.info(f"  Resampled: {sr}Hz → {self.target_sr}Hz")
            sr = self.target_sr
        
        # 6. VAD and silence removal
        if self.config.get('vad.enabled', True):
            self.logger.info("[6/6] Processing VAD...")
            audio, pause_stats = self.vad.remove_long_silence(
                audio, sr,
                max_silence_duration=2.0,
                min_speech_duration=0.3
            )
            self.logger.info(
                f"  VAD: {pause_stats['num_pauses']} pauses, "
                f"avg={pause_stats['avg_pause_duration']:.2f}s, "
                f"removed={pause_stats['silence_removed']:.2f}s"
            )
        else:
            pause_stats = {}
        
        duration_final = len(audio) / sr
        
        # Save output
        if output_path:
            AudioIO.save(output_path, audio, sr)
            self.logger.info(f"Saved to: {output_path}")
        
        self.logger.info("=" * 80)
        self.logger.info(f"✓ Complete: {duration_final:.2f}s")
        self.logger.info("=" * 80)
        
        result = {
            'audio': audio,
            'sample_rate': sr,
            'duration': duration_final,
            'output_path': output_path
        }
        
        if return_stats:
            result['stats'] = {
                'duration_original': duration_original,
                'duration_final': duration_final,
                'pause_stats': pause_stats
            }
        
        return result
    
    def process_batch(
        self,
        input_dir: str,
        output_dir: str,
        pattern: str = "*.wav"
    ):
        """Process all audio files in directory"""
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        audio_files = list(input_path.glob(pattern))
        self.logger.info(f"Found {len(audio_files)} files to process")
        
        results = []
        for i, audio_file in enumerate(audio_files, 1):
            self.logger.info(f"\n[{i}/{len(audio_files)}] {audio_file.name}")
            
            output_file = output_path / f"{audio_file.stem}_processed.wav"
            
            try:
                result = self.process(str(audio_file), str(output_file))
                results.append(result)
            except Exception as e:
                self.logger.error(f"Failed to process {audio_file}: {str(e)}")
        
        return results
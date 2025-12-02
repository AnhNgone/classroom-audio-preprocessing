"""Audio input/output utilities"""
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple, Optional
import warnings

class AudioIO:
    """Handle audio file I/O operations"""
    
    @staticmethod
    def load(
        filepath: str,
        sr: Optional[int] = None,
        mono: bool = True,
        offset: float = 0.0,
        duration: Optional[float] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Load audio file
        
        Args:
            filepath: Path to audio file
            sr: Target sample rate (None = native)
            mono: Convert to mono
            offset: Start reading after this time (seconds)
            duration: Only load this much audio (seconds)
        
        Returns:
            (audio_data, sample_rate)
        """
        try:
            y, sr_native = librosa.load(
                filepath,
                sr=sr,
                mono=mono,
                offset=offset,
                duration=duration
            )
            return y, sr if sr else sr_native
        except Exception as e:
            raise IOError(f"Failed to load audio file {filepath}: {str(e)}")
    
    @staticmethod
    def save(
        filepath: str,
        audio: np.ndarray,
        sr: int,
        subtype: str = 'PCM_16'
    ):
        """
        Save audio to file
        
        Args:
            filepath: Output file path
            audio: Audio data
            sr: Sample rate
            subtype: Audio format (PCM_16, PCM_24, FLOAT, etc.)
        """
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            sf.write(filepath, audio, sr, subtype=subtype)
        except Exception as e:
            raise IOError(f"Failed to save audio to {filepath}: {str(e)}")
    
    @staticmethod
    def get_duration(filepath: str) -> float:
        """Get audio duration in seconds"""
        try:
            return librosa.get_duration(path=filepath)
        except Exception as e:
            raise IOError(f"Failed to get duration of {filepath}: {str(e)}")
    
    @staticmethod
    def get_info(filepath: str) -> dict:
        """Get audio file information"""
        try:
            info = sf.info(filepath)
            return {
                'duration': info.duration,
                'sample_rate': info.samplerate,
                'channels': info.channels,
                'format': info.format,
                'subtype': info.subtype
            }
        except Exception as e:
            raise IOError(f"Failed to get info of {filepath}: {str(e)}")


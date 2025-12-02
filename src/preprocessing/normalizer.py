"""Audio normalization module"""
import numpy as np
import librosa

class AudioNormalizer:
    """Handle audio normalization"""
    
    def __init__(
        self,
        method: str = 'peak',
        target_level: float = 0.95
    ):
        """
        Args:
            method: 'peak', 'rms', or 'loudness'
            target_level: Target level (0-1 for peak, dB for others)
        """
        self.method = method
        self.target_level = target_level
    
    def normalize(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio"""
        if self.method == 'peak':
            return self._peak_normalize(audio)
        elif self.method == 'rms':
            return self._rms_normalize(audio)
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")
    
    def _peak_normalize(self, audio: np.ndarray) -> np.ndarray:
        """Peak normalization - preserves dynamic range"""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio * (self.target_level / max_val)
        return audio
    
    def _rms_normalize(self, audio: np.ndarray) -> np.ndarray:
        """RMS normalization"""
        rms = np.sqrt(np.mean(audio ** 2))
        if rms > 0:
            return audio * (self.target_level / rms)
        return audio
    
    def resample(
        self,
        audio: np.ndarray,
        orig_sr: int,
        target_sr: int
    ) -> np.ndarray:
        """Resample audio to target sample rate"""
        if orig_sr == target_sr:
            return audio
        
        return librosa.resample(
            audio,
            orig_sr=orig_sr,
            target_sr=target_sr,
            res_type='kaiser_best'
        )


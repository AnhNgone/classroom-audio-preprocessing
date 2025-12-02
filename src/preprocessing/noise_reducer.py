"""Noise reduction module"""
import numpy as np
import noisereduce as nr
from typing import Optional

class NoiseReducer:
    """Handle noise reduction for classroom audio"""
    
    def __init__(
        self,
        stationary: bool = False,
        prop_decrease: float = 0.8,
        freq_mask_smooth_hz: int = 500,
        time_mask_smooth_ms: int = 50
    ):
        """
        Args:
            stationary: Whether noise is stationary (False for classroom)
            prop_decrease: Proportion of noise to reduce (0-1)
            freq_mask_smooth_hz: Frequency smoothing
            time_mask_smooth_ms: Time smoothing
        """
        self.stationary = stationary
        self.prop_decrease = prop_decrease
        self.freq_mask_smooth_hz = freq_mask_smooth_hz
        self.time_mask_smooth_ms = time_mask_smooth_ms
    
    def reduce(
        self,
        audio: np.ndarray,
        sr: int,
        noise_sample: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Reduce noise in audio
        
        Args:
            audio: Input audio
            sr: Sample rate
            noise_sample: Optional noise profile (if None, auto-detect)
        
        Returns:
            Denoised audio
        """
        try:
            # Reduce noise
            reduced = nr.reduce_noise(
                y=audio,
                sr=sr,
                y_noise=noise_sample,
                stationary=self.stationary,
                prop_decrease=self.prop_decrease,
                freq_mask_smooth_hz=self.freq_mask_smooth_hz,
                time_mask_smooth_ms=self.time_mask_smooth_ms
            )
            
            # Calculate SNR improvement (estimate)
            noise_power = np.mean((audio - reduced) ** 2)
            signal_power = np.mean(reduced ** 2)
            
            if noise_power > 1e-10:
                snr_improvement = 10 * np.log10(signal_power / noise_power)
            else:
                snr_improvement = 0.0
            
            return reduced, snr_improvement
            
        except Exception as e:
            print(f"Warning: Noise reduction failed ({str(e)}), returning original")
            return audio, 0.0

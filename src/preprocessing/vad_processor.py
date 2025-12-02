"""Voice Activity Detection and silence removal"""
import numpy as np
import webrtcvad
from typing import List, Tuple, Dict

class VADProcessor:
    """Voice Activity Detection for speech/silence segmentation"""
    
    def __init__(
        self,
        aggressiveness: int = 2,
        frame_duration_ms: int = 30,
        padding_duration_ms: int = 300
    ):
        """
        Args:
            aggressiveness: VAD aggressiveness (0-3)
            frame_duration_ms: Frame size (10, 20, or 30 ms)
            padding_duration_ms: Padding around speech
        """
        self.aggressiveness = aggressiveness
        self.frame_duration_ms = frame_duration_ms
        self.padding_duration_ms = padding_duration_ms
        self.vad = webrtcvad.Vad(aggressiveness)
    
    def detect_speech(
        self,
        audio: np.ndarray,
        sr: int
    ) -> List[Tuple[float, float, bool]]:
        """
        Detect speech segments in audio
        
        Args:
            audio: Audio signal
            sr: Sample rate
        
        Returns:
            List of (start_time, end_time, is_speech) tuples
        """
        # Convert to int16 PCM
        audio_int16 = (audio * 32768).astype(np.int16)
        
        # Calculate frame size in samples
        frame_size = int(sr * self.frame_duration_ms / 1000)
        
        segments = []
        
        # Process frames
        for start in range(0, len(audio_int16), frame_size):
            end = min(start + frame_size, len(audio_int16))
            
            # Pad if needed
            if end - start < frame_size:
                frame = np.pad(
                    audio_int16[start:end],
                    (0, frame_size - (end - start)),
                    mode='constant'
                )
            else:
                frame = audio_int16[start:end]
            
            # Detect speech
            try:
                is_speech = self.vad.is_speech(frame.tobytes(), sr)
            except:
                is_speech = True  # Safe default
            
            start_time = start / sr
            end_time = end / sr
            segments.append((start_time, end_time, is_speech))
        
        return segments
    
    def merge_segments(
        self,
        segments: List[Tuple[float, float, bool]]
    ) -> List[Tuple[float, float, bool]]:
        """Merge consecutive segments of same type"""
        if not segments:
            return []
        
        merged = []
        current_start, current_end, current_type = segments[0]
        
        for start, end, is_speech in segments[1:]:
            if is_speech == current_type:
                current_end = end
            else:
                merged.append((current_start, current_end, current_type))
                current_start, current_end, current_type = start, end, is_speech
        
        merged.append((current_start, current_end, current_type))
        return merged
    
    def remove_long_silence(
        self,
        audio: np.ndarray,
        sr: int,
        max_silence_duration: float = 2.0,
        min_speech_duration: float = 0.3
    ) -> Tuple[np.ndarray, Dict]:
        """
        Remove excessively long silence while preserving pause information
        
        Args:
            audio: Input audio
            sr: Sample rate
            max_silence_duration: Max silence to keep (seconds)
            min_speech_duration: Min speech segment to keep (seconds)
        
        Returns:
            (processed_audio, pause_statistics)
        """
        # Detect speech
        segments = self.detect_speech(audio, sr)
        merged_segments = self.merge_segments(segments)
        
        # Build new audio
        new_audio = []
        pause_durations = []
        total_silence_removed = 0.0
        
        for start, end, is_speech in merged_segments:
            duration = end - start
            start_sample = int(start * sr)
            end_sample = int(end * sr)
            
            if is_speech:
                # Keep speech if long enough
                if duration >= min_speech_duration:
                    new_audio.append(audio[start_sample:end_sample])
            else:
                # Keep or trim silence
                if duration <= max_silence_duration:
                    new_audio.append(audio[start_sample:end_sample])
                    pause_durations.append(duration)
                else:
                    # Trim to max duration
                    keep_samples = int(max_silence_duration * sr)
                    new_audio.append(audio[start_sample:start_sample + keep_samples])
                    pause_durations.append(max_silence_duration)
                    total_silence_removed += (duration - max_silence_duration)
        
        # Concatenate
        if new_audio:
            processed = np.concatenate(new_audio)
        else:
            processed = audio
        
        # Calculate pause statistics
        pause_stats = {
            'num_pauses': len(pause_durations),
            'total_pause_duration': sum(pause_durations),
            'avg_pause_duration': np.mean(pause_durations) if pause_durations else 0.0,
            'max_pause_duration': max(pause_durations) if pause_durations else 0.0,
            'pause_rate': len(pause_durations) / (len(audio) / sr) if len(audio) > 0 else 0.0,
            'silence_removed': total_silence_removed
        }
        
        return processed, pause_stats
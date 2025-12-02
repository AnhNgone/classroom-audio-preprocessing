"""Visualization utilities for audio analysis"""
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from pathlib import Path
from typing import Optional, Tuple

class AudioVisualizer:
    """Visualize audio signals and features"""
    
    @staticmethod
    def plot_waveform(
        audio: np.ndarray,
        sr: int,
        title: str = "Waveform",
        figsize: Tuple[int, int] = (14, 4),
        save_path: Optional[str] = None
    ):
        """Plot audio waveform"""
        plt.figure(figsize=figsize)
        librosa.display.waveshow(audio, sr=sr, alpha=0.8)
        plt.title(title)
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_spectrogram(
        audio: np.ndarray,
        sr: int,
        n_fft: int = 2048,
        hop_length: int = 512,
        title: str = "Spectrogram",
        figsize: Tuple[int, int] = (14, 5),
        save_path: Optional[str] = None
    ):
        """Plot spectrogram"""
        D = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
        S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
        
        plt.figure(figsize=figsize)
        librosa.display.specshow(
            S_db,
            sr=sr,
            hop_length=hop_length,
            x_axis='time',
            y_axis='hz',
            cmap='viridis'
        )
        plt.colorbar(format='%+2.0f dB')
        plt.title(title)
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_mel_spectrogram(
        audio: np.ndarray,
        sr: int,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        title: str = "Mel Spectrogram",
        figsize: Tuple[int, int] = (14, 5),
        save_path: Optional[str] = None
    ):
        """Plot mel spectrogram"""
        S = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        S_db = librosa.power_to_db(S, ref=np.max)
        
        plt.figure(figsize=figsize)
        librosa.display.specshow(
            S_db,
            sr=sr,
            hop_length=hop_length,
            x_axis='time',
            y_axis='mel',
            cmap='magma'
        )
        plt.colorbar(format='%+2.0f dB')
        plt.title(title)
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_comparison(
        audios: list,
        sr: int,
        labels: list,
        title: str = "Audio Comparison",
        figsize: Tuple[int, int] = (14, 8),
        save_path: Optional[str] = None
    ):
        """Plot multiple audio waveforms for comparison"""
        n_plots = len(audios)
        fig, axes = plt.subplots(n_plots, 1, figsize=figsize, sharex=True)
        
        if n_plots == 1:
            axes = [axes]
        
        for i, (audio, label) in enumerate(zip(audios, labels)):
            librosa.display.waveshow(audio, sr=sr, ax=axes[i], alpha=0.8)
            axes[i].set_title(label)
            axes[i].set_ylabel('Amplitude')
        
        axes[-1].set_xlabel('Time (s)')
        fig.suptitle(title, fontsize=14, y=1.00)
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_diarization_timeline(
        diarization_result,
        audio_duration: float,
        title: str = "Speaker Diarization Timeline",
        figsize: Tuple[int, int] = (14, 6),
        save_path: Optional[str] = None
    ):
        """
        Plot speaker diarization timeline
        
        Args:
            diarization_result: pyannote diarization object
            audio_duration: Total audio duration in seconds
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Collect speaker segments
        speakers = {}
        for segment, _, speaker in diarization_result.itertracks(yield_label=True):
            if speaker not in speakers:
                speakers[speaker] = []
            speakers[speaker].append((segment.start, segment.end))
        
        # Plot each speaker's segments
        colors = plt.cm.tab10(np.linspace(0, 1, len(speakers)))
        
        for i, (speaker, segments) in enumerate(speakers.items()):
            for start, end in segments:
                ax.barh(
                    i,
                    end - start,
                    left=start,
                    height=0.8,
                    color=colors[i],
                    alpha=0.8,
                    label=speaker if (start, end) == segments[0] else ""
                )
        
        ax.set_yticks(range(len(speakers)))
        ax.set_yticklabels(list(speakers.keys()))
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Speaker')
        ax.set_xlim(0, audio_duration)
        ax.set_title(title)
        ax.grid(axis='x', alpha=0.3)
        
        # Remove duplicate labels
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_features(
        features: dict,
        feature_names: list,
        title: str = "Extracted Features",
        figsize: Tuple[int, int] = (14, 8),
        save_path: Optional[str] = None
    ):
        """Plot multiple features"""
        n_features = len(feature_names)
        fig, axes = plt.subplots(n_features, 1, figsize=figsize)
        
        if n_features == 1:
            axes = [axes]
        
        for i, fname in enumerate(feature_names):
            if fname in features:
                data = features[fname]
                if data.ndim == 1:
                    axes[i].plot(data, alpha=0.8)
                else:
                    axes[i].imshow(
                        data,
                        aspect='auto',
                        origin='lower',
                        cmap='viridis'
                    )
                    plt.colorbar(axes[i].images[0], ax=axes[i])
                
                axes[i].set_title(fname)
                axes[i].set_ylabel('Value')
        
        axes[-1].set_xlabel('Frame')
        fig.suptitle(title, fontsize=14, y=1.00)
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
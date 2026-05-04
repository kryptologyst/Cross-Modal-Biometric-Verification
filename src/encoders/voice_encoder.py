"""Voice encoder module for biometric verification."""

import torch
import torch.nn as nn
import torchaudio
from transformers import Wav2Vec2Model, Wav2Vec2Processor
from typing import Optional, Dict, Any, Union
import numpy as np
import librosa
import soundfile as sf


class VoiceEncoder(nn.Module):
    """Voice encoder using Wav2Vec2 for biometric verification.
    
    This module extracts voice embeddings using a pre-trained Wav2Vec2 model.
    It handles audio preprocessing, feature extraction, and embedding generation.
    
    Args:
        name: Model name ('wav2vec2' or 'wav2vec2-large')
        pretrained: Pre-trained model name or path
        embedding_dim: Dimension of voice embeddings
        device: Device to run the model on
    """
    
    def __init__(
        self,
        name: str = "wav2vec2",
        pretrained: str = "facebook/wav2vec2-base",
        embedding_dim: int = 768,
        device: Optional[str] = None
    ):
        super().__init__()
        
        self.name = name
        self.pretrained = pretrained
        self.embedding_dim = embedding_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize Wav2Vec2 model and processor
        self.processor = Wav2Vec2Processor.from_pretrained(pretrained)
        self.model = Wav2Vec2Model.from_pretrained(pretrained).to(self.device)
        
        # Freeze the base model for feature extraction
        for param in self.model.parameters():
            param.requires_grad = False
            
        # Projection layer to match embedding dimension
        if embedding_dim != self.model.config.hidden_size:
            self.projection = nn.Linear(
                self.model.config.hidden_size, 
                embedding_dim
            ).to(self.device)
        else:
            self.projection = nn.Identity()
            
        # Audio preprocessing parameters
        self.target_sample_rate = 16000
        self.max_length = 10.0  # seconds
        
    def preprocess_audio(self, audio: Union[str, np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Preprocess audio for voice encoding.
        
        Args:
            audio: Audio file path, numpy array, or tensor
            
        Returns:
            Preprocessed audio tensor [1, seq_len]
        """
        if isinstance(audio, str):
            # Load audio from file
            waveform, sample_rate = sf.read(audio)
            if len(waveform.shape) > 1:
                waveform = waveform.mean(axis=1)  # Convert to mono
        elif isinstance(audio, np.ndarray):
            waveform = audio
            sample_rate = self.target_sample_rate
        elif isinstance(audio, torch.Tensor):
            waveform = audio.numpy()
            sample_rate = self.target_sample_rate
        else:
            raise ValueError(f"Unsupported audio type: {type(audio)}")
            
        # Resample if necessary
        if sample_rate != self.target_sample_rate:
            waveform = librosa.resample(
                waveform, 
                orig_sr=sample_rate, 
                target_sr=self.target_sample_rate
            )
            
        # Truncate or pad to max length
        max_samples = int(self.max_length * self.target_sample_rate)
        if len(waveform) > max_samples:
            waveform = waveform[:max_samples]
        else:
            waveform = np.pad(waveform, (0, max_samples - len(waveform)))
            
        # Convert to tensor
        waveform_tensor = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)
        
        return waveform_tensor.to(self.device)
        
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract voice embeddings.
        
        Args:
            audio: Audio tensor [B, seq_len]
            
        Returns:
            Voice embeddings [B, embedding_dim]
        """
        # Process audio through Wav2Vec2
        with torch.no_grad():
            # Get features from the model
            outputs = self.model(audio)
            
            # Use the last hidden state and pool over time dimension
            # Take mean pooling over the sequence length
            embeddings = outputs.last_hidden_state.mean(dim=1)
            
        # Project to desired embedding dimension
        embeddings = self.projection(embeddings)
        
        # L2 normalize embeddings
        embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        
        return embeddings
        
    def encode_from_path(self, audio_path: str) -> torch.Tensor:
        """Encode voice from audio file path.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Voice embedding [1, embedding_dim]
        """
        try:
            processed_audio = self.preprocess_audio(audio_path)
            return self.forward(processed_audio)
        except Exception as e:
            print(f"Error processing audio {audio_path}: {e}")
            return torch.zeros(1, self.embedding_dim).to(self.device)
            
    def encode_from_array(self, audio_array: np.ndarray) -> torch.Tensor:
        """Encode voice from numpy array.
        
        Args:
            audio_array: Audio as numpy array
            
        Returns:
            Voice embedding [1, embedding_dim]
        """
        processed_audio = self.preprocess_audio(audio_array)
        return self.forward(processed_audio)
        
    def extract_features(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract intermediate features for analysis.
        
        Args:
            audio: Audio tensor [B, seq_len]
            
        Returns:
            Dictionary with intermediate features
        """
        with torch.no_grad():
            outputs = self.model(audio)
            
        return {
            "last_hidden_state": outputs.last_hidden_state,
            "extract_features": outputs.extract_features,
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions
        }
        
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information.
        
        Returns:
            Dictionary with model information
        """
        return {
            "name": self.name,
            "pretrained": self.pretrained,
            "embedding_dim": self.embedding_dim,
            "device": self.device,
            "target_sample_rate": self.target_sample_rate,
            "max_length": self.max_length,
            "total_params": sum(p.numel() for p in self.parameters())
        }

"""Cross-modal fusion module for biometric verification."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any


class CrossModalFusion(nn.Module):
    """Cross-modal fusion module for combining face and voice embeddings.
    
    This module implements different fusion strategies for combining
    face and voice embeddings in biometric verification.
    
    Args:
        method: Fusion method ('concat', 'attention', 'cross_attention')
        face_dim: Dimension of face embeddings
        voice_dim: Dimension of voice embeddings
        hidden_dim: Hidden dimension for fusion layers
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        method: str = "concat",
        face_dim: int = 512,
        voice_dim: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.method = method
        self.face_dim = face_dim
        self.voice_dim = voice_dim
        self.hidden_dim = hidden_dim
        
        if method == "concat":
            self._init_concat_fusion()
        elif method == "attention":
            self._init_attention_fusion()
        elif method == "cross_attention":
            self._init_cross_attention_fusion()
        else:
            raise ValueError(f"Unknown fusion method: {method}")
            
        self.dropout = nn.Dropout(dropout)
        
    def _init_concat_fusion(self):
        """Initialize concatenation-based fusion."""
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.face_dim + self.voice_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout.p),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout.p)
        )
        
    def _init_attention_fusion(self):
        """Initialize attention-based fusion."""
        # Project both modalities to same dimension
        self.face_proj = nn.Linear(self.face_dim, self.hidden_dim)
        self.voice_proj = nn.Linear(self.voice_dim, self.hidden_dim)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=8,
            dropout=self.dropout.p,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout.p)
        )
        
    def _init_cross_attention_fusion(self):
        """Initialize cross-attention fusion."""
        # Project both modalities to same dimension
        self.face_proj = nn.Linear(self.face_dim, self.hidden_dim)
        self.voice_proj = nn.Linear(self.voice_dim, self.hidden_dim)
        
        # Cross-attention layers
        self.face_to_voice_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=8,
            dropout=self.dropout.p,
            batch_first=True
        )
        
        self.voice_to_face_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=8,
            dropout=self.dropout.p,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout.p)
        )
        
    def forward(self, face_embeddings: torch.Tensor, voice_embeddings: torch.Tensor) -> torch.Tensor:
        """Fuse face and voice embeddings.
        
        Args:
            face_embeddings: Face embeddings [B, face_dim]
            voice_embeddings: Voice embeddings [B, voice_dim]
            
        Returns:
            Fused embeddings [B, hidden_dim]
        """
        if self.method == "concat":
            return self._concat_fusion(face_embeddings, voice_embeddings)
        elif self.method == "attention":
            return self._attention_fusion(face_embeddings, voice_embeddings)
        elif self.method == "cross_attention":
            return self._cross_attention_fusion(face_embeddings, voice_embeddings)
        else:
            raise ValueError(f"Unknown fusion method: {self.method}")
            
    def _concat_fusion(self, face_embeddings: torch.Tensor, voice_embeddings: torch.Tensor) -> torch.Tensor:
        """Concatenation-based fusion."""
        # Concatenate embeddings
        fused = torch.cat([face_embeddings, voice_embeddings], dim=1)
        
        # Apply fusion layers
        fused = self.fusion_layer(fused)
        
        return fused
        
    def _attention_fusion(self, face_embeddings: torch.Tensor, voice_embeddings: torch.Tensor) -> torch.Tensor:
        """Attention-based fusion."""
        # Project to same dimension
        face_proj = self.face_proj(face_embeddings).unsqueeze(1)  # [B, 1, hidden_dim]
        voice_proj = self.voice_proj(voice_embeddings).unsqueeze(1)  # [B, 1, hidden_dim]
        
        # Stack modalities
        modalities = torch.cat([face_proj, voice_proj], dim=1)  # [B, 2, hidden_dim]
        
        # Self-attention
        attended, _ = self.attention(modalities, modalities, modalities)
        
        # Pool over modalities
        fused = attended.mean(dim=1)  # [B, hidden_dim]
        
        # Apply output projection
        fused = self.output_proj(fused)
        
        return fused
        
    def _cross_attention_fusion(self, face_embeddings: torch.Tensor, voice_embeddings: torch.Tensor) -> torch.Tensor:
        """Cross-attention fusion."""
        # Project to same dimension
        face_proj = self.face_proj(face_embeddings).unsqueeze(1)  # [B, 1, hidden_dim]
        voice_proj = self.voice_proj(voice_embeddings).unsqueeze(1)  # [B, 1, hidden_dim]
        
        # Cross-attention: face attends to voice
        face_attended, _ = self.face_to_voice_attn(face_proj, voice_proj, voice_proj)
        
        # Cross-attention: voice attends to face
        voice_attended, _ = self.voice_to_face_attn(voice_proj, face_proj, face_proj)
        
        # Concatenate attended features
        fused = torch.cat([face_attended.squeeze(1), voice_attended.squeeze(1)], dim=1)
        
        # Apply output projection
        fused = self.output_proj(fused)
        
        return fused
        
    def get_fusion_info(self) -> Dict[str, Any]:
        """Get fusion module information.
        
        Returns:
            Dictionary with fusion information
        """
        return {
            "method": self.method,
            "face_dim": self.face_dim,
            "voice_dim": self.voice_dim,
            "hidden_dim": self.hidden_dim,
            "total_params": sum(p.numel() for p in self.parameters())
        }

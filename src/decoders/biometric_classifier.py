"""Biometric classifier module for verification."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any


class BiometricClassifier(nn.Module):
    """Biometric classifier for verification tasks.
    
    This module takes fused embeddings and outputs verification scores
    for biometric matching tasks.
    
    Args:
        input_dim: Input embedding dimension
        hidden_dims: List of hidden layer dimensions
        dropout: Dropout rate
        num_classes: Number of output classes (2 for match/no-match)
    """
    
    def __init__(
        self,
        input_dim: int = 256,
        hidden_dims: List[int] = [512, 256, 128],
        dropout: float = 0.3,
        num_classes: int = 2
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        
        # Build classifier layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim
            
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
                
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Forward pass through classifier.
        
        Args:
            embeddings: Input embeddings [B, input_dim]
            
        Returns:
            Classification logits [B, num_classes]
        """
        return self.classifier(embeddings)
        
    def predict_proba(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Predict class probabilities.
        
        Args:
            embeddings: Input embeddings [B, input_dim]
            
        Returns:
            Class probabilities [B, num_classes]
        """
        logits = self.forward(embeddings)
        return F.softmax(logits, dim=1)
        
    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Predict class labels.
        
        Args:
            embeddings: Input embeddings [B, input_dim]
            
        Returns:
            Predicted class labels [B]
        """
        logits = self.forward(embeddings)
        return torch.argmax(logits, dim=1)
        
    def get_classifier_info(self) -> Dict[str, Any]:
        """Get classifier information.
        
        Returns:
            Dictionary with classifier information
        """
        return {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "num_classes": self.num_classes,
            "total_params": sum(p.numel() for p in self.parameters())
        }

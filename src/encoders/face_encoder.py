"""Face encoder module for biometric verification."""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any
from facenet_pytorch import MTCNN, InceptionResnetV1
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


class FaceEncoder(nn.Module):
    """Face encoder using FaceNet for biometric verification.
    
    This module extracts face embeddings using a pre-trained FaceNet model.
    It handles face detection, alignment, and feature extraction.
    
    Args:
        name: Model name ('facenet' or 'insightface')
        pretrained: Whether to use pre-trained weights
        embedding_dim: Dimension of face embeddings
        device: Device to run the model on
    """
    
    def __init__(
        self,
        name: str = "facenet",
        pretrained: bool = True,
        embedding_dim: int = 512,
        device: Optional[str] = None
    ):
        super().__init__()
        
        self.name = name
        self.embedding_dim = embedding_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        if name == "facenet":
            self._init_facenet(pretrained)
        elif name == "insightface":
            self._init_insightface(pretrained)
        else:
            raise ValueError(f"Unknown face encoder: {name}")
            
        # Face detection and preprocessing
        self.mtcnn = MTCNN(
            image_size=160,
            margin=0,
            min_face_size=20,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            device=self.device
        )
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
    def _init_facenet(self, pretrained: bool):
        """Initialize FaceNet model."""
        self.model = InceptionResnetV1(
            pretrained='vggface2' if pretrained else None,
            classify=False,
            dropout_prob=0.6
        ).to(self.device)
        
    def _init_insightface(self, pretrained: bool):
        """Initialize InsightFace model."""
        # Placeholder for InsightFace implementation
        # In practice, you would use the insightface library
        raise NotImplementedError("InsightFace implementation not yet available")
        
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for face detection and encoding.
        
        Args:
            image: PIL Image
            
        Returns:
            Preprocessed tensor
        """
        # Convert PIL to numpy for MTCNN
        img_array = np.array(image)
        
        # Detect and crop face
        face_tensor = self.mtcnn(img_array)
        
        if face_tensor is None:
            # If no face detected, return zero tensor
            return torch.zeros(1, 3, 160, 160).to(self.device)
            
        return face_tensor.unsqueeze(0).to(self.device)
        
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract face embeddings.
        
        Args:
            images: Batch of face images [B, C, H, W]
            
        Returns:
            Face embeddings [B, embedding_dim]
        """
        with torch.no_grad():
            embeddings = self.model(images)
            
        # L2 normalize embeddings
        embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        
        return embeddings
        
    def encode_from_path(self, image_path: str) -> torch.Tensor:
        """Encode face from image path.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Face embedding [1, embedding_dim]
        """
        try:
            image = Image.open(image_path).convert('RGB')
            processed_image = self.preprocess_image(image)
            return self.forward(processed_image)
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return torch.zeros(1, self.embedding_dim).to(self.device)
            
    def encode_from_pil(self, image: Image.Image) -> torch.Tensor:
        """Encode face from PIL Image.
        
        Args:
            image: PIL Image
            
        Returns:
            Face embedding [1, embedding_dim]
        """
        processed_image = self.preprocess_image(image)
        return self.forward(processed_image)
        
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information.
        
        Returns:
            Dictionary with model information
        """
        return {
            "name": self.name,
            "embedding_dim": self.embedding_dim,
            "device": self.device,
            "pretrained": True,
            "total_params": sum(p.numel() for p in self.parameters())
        }

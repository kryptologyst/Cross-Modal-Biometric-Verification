"""Data loading and preprocessing for biometric verification."""

import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional, Any
import random
from pathlib import Path


class BiometricDataset(Dataset):
    """Dataset for biometric verification tasks.
    
    This dataset handles face-voice pairs for biometric verification.
    It supports both positive (same person) and negative (different person) pairs.
    
    Args:
        data_dir: Root directory containing data
        annotations_file: Path to annotations JSON file
        split: Dataset split ('train', 'val', 'test')
        transform: Image transforms
        audio_transform: Audio transforms
        max_audio_length: Maximum audio length in seconds
    """
    
    def __init__(
        self,
        data_dir: str,
        annotations_file: str,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        audio_transform: Optional[Any] = None,
        max_audio_length: float = 10.0
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_audio_length = max_audio_length
        
        # Load annotations
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
            
        # Filter by split
        self.data = [item for item in self.annotations if item['split'] == split]
        
        # Set up transforms
        self.transform = transform or self._get_default_image_transform()
        self.audio_transform = audio_transform
        
        # Audio parameters
        self.sample_rate = 16000
        
    def _get_default_image_transform(self) -> transforms.Compose:
        """Get default image transforms."""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def _load_image(self, image_path: str) -> Image.Image:
        """Load and preprocess image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            PIL Image
        """
        full_path = self.data_dir / "images" / image_path
        image = Image.open(full_path).convert('RGB')
        return image
        
    def _load_audio(self, audio_path: str) -> torch.Tensor:
        """Load and preprocess audio.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Audio tensor [seq_len]
        """
        full_path = self.data_dir / "audio" / audio_path
        
        # Load audio
        waveform, sample_rate = torchaudio.load(full_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
            
        # Resample if necessary
        if sample_rate != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.sample_rate)
            waveform = resampler(waveform)
            
        # Truncate or pad to max length
        max_samples = int(self.max_audio_length * self.sample_rate)
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]
        else:
            padding = max_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
            
        return waveform.squeeze(0)  # Remove channel dimension
        
    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.data)
        
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get item by index.
        
        Args:
            idx: Item index
            
        Returns:
            Dictionary containing:
                - face_image: Face image tensor
                - voice_audio: Voice audio tensor
                - label: Binary label (1 for match, 0 for no match)
                - metadata: Additional metadata
        """
        item = self.data[idx]
        
        # Load face image
        face_image = self._load_image(item['face_image'])
        face_image = self.transform(face_image)
        
        # Load voice audio
        voice_audio = self._load_audio(item['voice_audio'])
        
        # Apply audio transforms if provided
        if self.audio_transform:
            voice_audio = self.audio_transform(voice_audio)
            
        return {
            'face_image': face_image,
            'voice_audio': voice_audio,
            'label': torch.tensor(item['label'], dtype=torch.long),
            'metadata': {
                'face_image_path': item['face_image'],
                'voice_audio_path': item['voice_audio'],
                'person_id': item.get('person_id', 'unknown'),
                'pair_id': item.get('pair_id', idx)
            }
        }


class BiometricDataModule:
    """Data module for biometric verification.
    
    This class handles data loading, preprocessing, and provides
    train/val/test dataloaders for biometric verification tasks.
    """
    
    def __init__(
        self,
        data_dir: str,
        annotations_file: str,
        batch_size: int = 32,
        num_workers: int = 4,
        max_audio_length: float = 10.0,
        train_split: float = 0.7,
        val_split: float = 0.15,
        test_split: float = 0.15
    ):
        self.data_dir = data_dir
        self.annotations_file = annotations_file
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_audio_length = max_audio_length
        
        # Validate splits
        assert abs(train_split + val_split + test_split - 1.0) < 1e-6, "Splits must sum to 1.0"
        
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        
        # Set up transforms
        self._setup_transforms()
        
    def _setup_transforms(self):
        """Set up data transforms."""
        # Image transforms
        self.train_image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.val_image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Audio transforms
        self.train_audio_transform = torchaudio.transforms.Compose([
            torchaudio.transforms.Vol(0.2),  # Random volume change
        ])
        
        self.val_audio_transform = None
        
    def create_datasets(self) -> Tuple[BiometricDataset, BiometricDataset, BiometricDataset]:
        """Create train, validation, and test datasets.
        
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        train_dataset = BiometricDataset(
            data_dir=self.data_dir,
            annotations_file=self.annotations_file,
            split="train",
            transform=self.train_image_transform,
            audio_transform=self.train_audio_transform,
            max_audio_length=self.max_audio_length
        )
        
        val_dataset = BiometricDataset(
            data_dir=self.data_dir,
            annotations_file=self.annotations_file,
            split="val",
            transform=self.val_image_transform,
            audio_transform=self.val_audio_transform,
            max_audio_length=self.max_audio_length
        )
        
        test_dataset = BiometricDataset(
            data_dir=self.data_dir,
            annotations_file=self.annotations_file,
            split="test",
            transform=self.val_image_transform,
            audio_transform=self.val_audio_transform,
            max_audio_length=self.max_audio_length
        )
        
        return train_dataset, val_dataset, test_dataset
        
    def create_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Create train, validation, and test dataloaders.
        
        Returns:
            Tuple of (train_dataloader, val_dataloader, test_dataloader)
        """
        train_dataset, val_dataset, test_dataset = self.create_datasets()
        
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True
        )
        
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False
        )
        
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False
        )
        
        return train_dataloader, val_dataloader, test_dataloader
        
    def get_dataset_info(self) -> Dict[str, Any]:
        """Get dataset information.
        
        Returns:
            Dictionary with dataset information
        """
        train_dataset, val_dataset, test_dataset = self.create_datasets()
        
        return {
            "train_size": len(train_dataset),
            "val_size": len(val_dataset),
            "test_size": len(test_dataset),
            "total_size": len(train_dataset) + len(val_dataset) + len(test_dataset),
            "batch_size": self.batch_size,
            "max_audio_length": self.max_audio_length,
            "sample_rate": 16000
        }


def create_sample_annotations(data_dir: str, num_samples: int = 100) -> str:
    """Create sample annotations file for testing.
    
    Args:
        data_dir: Data directory
        num_samples: Number of samples to create
        
    Returns:
        Path to created annotations file
    """
    data_path = Path(data_dir)
    images_dir = data_path / "images"
    audio_dir = data_path / "audio"
    
    # Create directories if they don't exist
    images_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample annotations
    annotations = []
    
    # Create some sample person IDs
    person_ids = [f"person_{i:03d}" for i in range(10)]
    
    for i in range(num_samples):
        # Randomly assign person IDs
        person_id = random.choice(person_ids)
        
        # Create positive and negative pairs
        if i % 2 == 0:  # Positive pair (same person)
            face_image = f"{person_id}_face_{i:03d}.jpg"
            voice_audio = f"{person_id}_voice_{i:03d}.wav"
            label = 1
        else:  # Negative pair (different person)
            face_person = random.choice(person_ids)
            voice_person = random.choice([p for p in person_ids if p != face_person])
            face_image = f"{face_person}_face_{i:03d}.jpg"
            voice_audio = f"{voice_person}_voice_{i:03d}.wav"
            label = 0
            
        # Assign split
        if i < int(num_samples * 0.7):
            split = "train"
        elif i < int(num_samples * 0.85):
            split = "val"
        else:
            split = "test"
            
        annotations.append({
            "face_image": face_image,
            "voice_audio": voice_audio,
            "label": label,
            "person_id": person_id,
            "pair_id": i,
            "split": split
        })
        
    # Save annotations
    annotations_file = data_path / "annotations.json"
    with open(annotations_file, 'w') as f:
        json.dump(annotations, f, indent=2)
        
    return str(annotations_file)

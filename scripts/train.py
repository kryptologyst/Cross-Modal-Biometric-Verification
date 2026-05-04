"""Training script for biometric verification model."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import argparse
import yaml
from pathlib import Path
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from omegaconf import OmegaConf

# Import our modules
from src.models.biometric_verification import BiometricVerificationModel
from src.encoders.face_encoder import FaceEncoder
from src.encoders.voice_encoder import VoiceEncoder
from src.fusion.cross_modal_fusion import CrossModalFusion
from src.decoders.biometric_classifier import BiometricClassifier
from src.data.biometric_dataset import BiometricDataModule, create_sample_annotations
from src.eval.biometric_metrics import BiometricMetrics
from src.utils.training_utils import set_seed, get_device, setup_logging


class BiometricTrainer:
    """Trainer for biometric verification model."""
    
    def __init__(self, config_path: str):
        """Initialize trainer with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = OmegaConf.load(config_path)
        
        # Set up logging
        setup_logging(self.config.logging.level)
        self.logger = logging.getLogger(__name__)
        
        # Set seed for reproducibility
        set_seed(self.config.seed)
        
        # Set device
        self.device = get_device(self.config.device)
        self.logger.info(f"Using device: {self.device}")
        
        # Initialize components
        self._setup_data()
        self._setup_model()
        self._setup_optimizer()
        self._setup_loss()
        self._setup_metrics()
        
        # Training state
        self.current_epoch = 0
        self.best_eer = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.val_eers = []
        
    def _setup_data(self):
        """Set up data loaders."""
        self.logger.info("Setting up data loaders...")
        
        # Create sample data if annotations don't exist
        annotations_file = Path(self.config.data.annotations_file)
        if not annotations_file.exists():
            self.logger.info("Creating sample annotations...")
            create_sample_annotations(
                self.config.data.root_dir,
                num_samples=1000
            )
        
        # Create data module
        self.data_module = BiometricDataModule(
            data_dir=self.config.data.root_dir,
            annotations_file=self.config.data.annotations_file,
            batch_size=self.config.train.batch_size,
            num_workers=4,
            max_audio_length=self.config.data.audio_max_length
        )
        
        # Create dataloaders
        self.train_loader, self.val_loader, self.test_loader = self.data_module.create_dataloaders()
        
        # Log dataset info
        dataset_info = self.data_module.get_dataset_info()
        self.logger.info(f"Dataset info: {dataset_info}")
        
    def _setup_model(self):
        """Set up the model."""
        self.logger.info("Setting up model...")
        
        # Initialize components
        face_encoder = FaceEncoder(
            name=self.config.model.face_encoder.name,
            pretrained=self.config.model.face_encoder.pretrained,
            embedding_dim=self.config.model.face_encoder.embedding_dim,
            device=self.device
        )
        
        voice_encoder = VoiceEncoder(
            name=self.config.model.voice_encoder.name,
            pretrained=self.config.model.voice_encoder.pretrained,
            embedding_dim=self.config.model.voice_encoder.embedding_dim,
            device=self.device
        )
        
        fusion = CrossModalFusion(
            method=self.config.model.fusion.method,
            face_dim=self.config.model.face_encoder.embedding_dim,
            voice_dim=self.config.model.voice_encoder.embedding_dim,
            hidden_dim=self.config.model.fusion.hidden_dim
        )
        
        classifier = BiometricClassifier(
            input_dim=self.config.model.fusion.hidden_dim,
            hidden_dims=self.config.model.classifier.hidden_dims,
            dropout=self.config.model.classifier.dropout,
            num_classes=self.config.model.classifier.num_classes
        )
        
        # Create model
        self.model = BiometricVerificationModel(
            face_encoder=face_encoder,
            voice_encoder=voice_encoder,
            fusion=fusion,
            classifier=classifier
        ).to(self.device)
        
        # Log model info
        model_info = self.model.get_model_info()
        self.logger.info(f"Model info: {model_info}")
        
    def _setup_optimizer(self):
        """Set up optimizer and scheduler."""
        self.logger.info("Setting up optimizer...")
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.train.learning_rate,
            weight_decay=self.config.train.weight_decay
        )
        
        # Scheduler
        if self.config.train.scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.train.num_epochs
            )
        else:
            self.scheduler = None
            
    def _setup_loss(self):
        """Set up loss function."""
        self.logger.info("Setting up loss function...")
        
        loss_name = self.config.train.loss.name
        
        if loss_name == "cross_entropy":
            self.criterion = nn.CrossEntropyLoss()
        elif loss_name == "triplet":
            self.criterion = nn.TripletMarginLoss(margin=self.config.train.loss.margin)
        else:
            raise ValueError(f"Unknown loss function: {loss_name}")
            
    def _setup_metrics(self):
        """Set up evaluation metrics."""
        self.train_metrics = BiometricMetrics()
        self.val_metrics = BiometricMetrics()
        
    def train_epoch(self) -> float:
        """Train for one epoch.
        
        Returns:
            Average training loss
        """
        self.model.train()
        self.train_metrics.reset()
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch in pbar:
            # Move to device
            face_images = batch['face_image'].to(self.device)
            voice_audio = batch['voice_audio'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            outputs = self.model(face_images, voice_audio)
            logits = outputs['logits']
            
            # Compute loss
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            predictions = torch.argmax(logits, dim=1)
            scores = torch.softmax(logits, dim=1)[:, 1]  # Match probability
            
            self.train_metrics.update(predictions, labels, scores)
            
            # Update progress
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{self.train_metrics.compute_accuracy():.4f}"
            })
            
        return total_loss / num_batches
        
    def validate_epoch(self) -> float:
        """Validate for one epoch.
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        self.val_metrics.reset()
        
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for batch in pbar:
                # Move to device
                face_images = batch['face_image'].to(self.device)
                voice_audio = batch['voice_audio'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                outputs = self.model(face_images, voice_audio)
                logits = outputs['logits']
                
                # Compute loss
                loss = self.criterion(logits, labels)
                
                # Update metrics
                predictions = torch.argmax(logits, dim=1)
                scores = torch.softmax(logits, dim=1)[:, 1]  # Match probability
                
                self.val_metrics.update(predictions, labels, scores)
                
                # Update progress
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'acc': f"{self.val_metrics.compute_accuracy():.4f}"
                })
                
        return total_loss / num_batches
        
    def train(self):
        """Main training loop."""
        self.logger.info("Starting training...")
        
        for epoch in range(self.config.train.num_epochs):
            self.current_epoch = epoch
            
            # Training
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validation
            val_loss = self.validate_epoch()
            self.val_losses.append(val_loss)
            
            # Compute metrics
            val_eer, _ = self.val_metrics.compute_eer()
            self.val_eers.append(val_eer)
            
            # Log epoch results
            self.logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, EER: {val_eer:.4f}")
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
                
            # Save best model
            if val_eer < self.best_eer:
                self.best_eer = val_eer
                self.save_checkpoint(f"best_model_epoch_{epoch}.pt")
                
            # Save checkpoint
            if epoch % self.config.train.save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch}.pt")
                
        self.logger.info("Training completed!")
        
    def save_checkpoint(self, filename: str):
        """Save model checkpoint.
        
        Args:
            filename: Checkpoint filename
        """
        checkpoint_path = Path("checkpoints") / filename
        checkpoint_path.parent.mkdir(exist_ok=True)
        
        torch.save({
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_eers': self.val_eers,
            'best_eer': self.best_eer,
            'config': self.config
        }, checkpoint_path)
        
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        
    def plot_training_curves(self):
        """Plot training curves."""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        axes[0].plot(self.train_losses, label='Train Loss')
        axes[0].plot(self.val_losses, label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # EER curve
        axes[1].plot(self.val_eers, label='Validation EER')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('EER')
        axes[1].set_title('Validation Equal Error Rate')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('assets/training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train biometric verification model")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = BiometricTrainer(args.config)
    
    # Resume from checkpoint if provided
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=trainer.device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if trainer.scheduler and checkpoint['scheduler_state_dict']:
            trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        trainer.current_epoch = checkpoint['epoch']
        trainer.train_losses = checkpoint['train_losses']
        trainer.val_losses = checkpoint['val_losses']
        trainer.val_eers = checkpoint['val_eers']
        trainer.best_eer = checkpoint['best_eer']
        
        trainer.logger.info(f"Resumed from checkpoint: {args.resume}")
    
    # Start training
    trainer.train()
    
    # Plot training curves
    trainer.plot_training_curves()
    
    # Print final metrics
    trainer.val_metrics.print_summary()


if __name__ == "__main__":
    main()

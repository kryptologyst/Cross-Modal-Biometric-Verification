"""Evaluation script for biometric verification model."""

import torch
import argparse
import yaml
from pathlib import Path
import logging
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
import seaborn as sns

# Import our modules
from src.models.biometric_verification import BiometricVerificationModel
from src.encoders.face_encoder import FaceEncoder
from src.encoders.voice_encoder import VoiceEncoder
from src.fusion.cross_modal_fusion import CrossModalFusion
from src.decoders.biometric_classifier import BiometricClassifier
from src.data.biometric_dataset import BiometricDataModule
from src.eval.biometric_metrics import BiometricMetrics
from src.utils.training_utils import set_seed, get_device, setup_logging


class BiometricEvaluator:
    """Evaluator for biometric verification model."""
    
    def __init__(self, config_path: str, checkpoint_path: str):
        """Initialize evaluator.
        
        Args:
            config_path: Path to configuration file
            checkpoint_path: Path to model checkpoint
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
        self._load_checkpoint(checkpoint_path)
        self._setup_metrics()
        
    def _setup_data(self):
        """Set up data loaders."""
        self.logger.info("Setting up data loaders...")
        
        # Create data module
        self.data_module = BiometricDataModule(
            data_dir=self.config.data.root_dir,
            annotations_file=self.config.data.annotations_file,
            batch_size=self.config.train.batch_size,
            num_workers=4,
            max_audio_length=self.config.data.audio_max_length
        )
        
        # Create test dataloader
        _, _, self.test_loader = self.data_module.create_dataloaders()
        
        # Log dataset info
        dataset_info = self.data_module.get_dataset_info()
        self.logger.info(f"Test dataset size: {dataset_info['test_size']}")
        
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
        
    def _load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        self.logger.info(f"Loading checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.logger.info("Checkpoint loaded successfully")
        
    def _setup_metrics(self):
        """Set up evaluation metrics."""
        self.metrics = BiometricMetrics()
        
    def evaluate(self):
        """Run evaluation on test set."""
        self.logger.info("Starting evaluation...")
        
        self.model.eval()
        self.metrics.reset()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):
                # Move to device
                face_images = batch['face_image'].to(self.device)
                voice_audio = batch['voice_audio'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                outputs = self.model(face_images, voice_audio)
                logits = outputs['logits']
                
                # Get predictions and scores
                predictions = torch.argmax(logits, dim=1)
                scores = torch.softmax(logits, dim=1)[:, 1]  # Match probability
                
                # Update metrics
                self.metrics.update(predictions, labels, scores)
                
                if batch_idx % 10 == 0:
                    self.logger.info(f"Processed batch {batch_idx}/{len(self.test_loader)}")
                    
        # Compute final metrics
        self._compute_final_metrics()
        
    def _compute_final_metrics(self):
        """Compute and display final metrics."""
        self.logger.info("Computing final metrics...")
        
        # Get all metrics
        summary = self.metrics.get_summary()
        
        # Print summary
        self.metrics.print_summary()
        
        # Save metrics to file
        metrics_file = Path("assets") / "evaluation_metrics.json"
        metrics_file.parent.mkdir(exist_ok=True)
        
        import json
        with open(metrics_file, 'w') as f:
            json.dump(summary, f, indent=2)
            
        self.logger.info(f"Metrics saved to: {metrics_file}")
        
        # Generate plots
        self._generate_plots()
        
    def _generate_plots(self):
        """Generate evaluation plots."""
        self.logger.info("Generating evaluation plots...")
        
        # Create assets directory
        assets_dir = Path("assets")
        assets_dir.mkdir(exist_ok=True)
        
        # ROC curve
        roc_fig = self.metrics.plot_roc_curve(save_path=str(assets_dir / "roc_curve.png"))
        
        # DET curve
        det_fig = self.metrics.plot_det_curve(save_path=str(assets_dir / "det_curve.png"))
        
        self.logger.info("Plots saved to assets/ directory")
        
    def run_ablation_study(self):
        """Run ablation study on different fusion methods."""
        self.logger.info("Running ablation study...")
        
        fusion_methods = ["concat", "attention", "cross_attention"]
        results = {}
        
        for method in fusion_methods:
            self.logger.info(f"Testing fusion method: {method}")
            
            # Update fusion method
            self.model.fusion.method = method
            
            # Reinitialize fusion
            self.model.fusion = CrossModalFusion(
                method=method,
                face_dim=self.config.model.face_encoder.embedding_dim,
                voice_dim=self.config.model.voice_encoder.embedding_dim,
                hidden_dim=self.config.model.fusion.hidden_dim
            ).to(self.device)
            
            # Evaluate
            self.metrics.reset()
            self.evaluate()
            
            # Store results
            results[method] = self.metrics.get_summary()
            
        # Save ablation results
        ablation_file = Path("assets") / "ablation_study.json"
        import json
        with open(ablation_file, 'w') as f:
            json.dump(results, f, indent=2)
            
        self.logger.info(f"Ablation study results saved to: {ablation_file}")
        
        # Print comparison
        print("\n" + "="*60)
        print("ABLATION STUDY RESULTS")
        print("="*60)
        print(f"{'Method':<20} {'EER':<10} {'minDCF':<10} {'ROC AUC':<10} {'Accuracy':<10}")
        print("-"*60)
        
        for method, metrics in results.items():
            print(f"{method:<20} {metrics['eer']:<10.4f} {metrics['mindcf']:<10.4f} "
                  f"{metrics['roc_auc']:<10.4f} {metrics['accuracy']:<10.4f}")
        print("="*60)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate biometric verification model")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--ablation", action="store_true", help="Run ablation study")
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = BiometricEvaluator(args.config, args.checkpoint)
    
    if args.ablation:
        # Run ablation study
        evaluator.run_ablation_study()
    else:
        # Run standard evaluation
        evaluator.evaluate()


if __name__ == "__main__":
    main()

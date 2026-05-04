"""Biometric evaluation metrics."""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns


class BiometricMetrics:
    """Biometric evaluation metrics for verification tasks.
    
    This class implements standard biometric evaluation metrics including
    EER (Equal Error Rate), minDCF (minimum Detection Cost Function),
    ROC curves, and other verification metrics.
    """
    
    def __init__(self):
        self.reset()
        
    def reset(self):
        """Reset all stored metrics."""
        self.predictions = []
        self.labels = []
        self.scores = []
        
    def update(self, predictions: torch.Tensor, labels: torch.Tensor, scores: torch.Tensor):
        """Update metrics with new batch of predictions.
        
        Args:
            predictions: Predicted labels [B]
            labels: Ground truth labels [B]
            scores: Similarity scores [B]
        """
        self.predictions.extend(predictions.cpu().numpy())
        self.labels.extend(labels.cpu().numpy())
        self.scores.extend(scores.cpu().numpy())
        
    def compute_eer(self) -> Tuple[float, float]:
        """Compute Equal Error Rate (EER).
        
        Returns:
            Tuple of (EER, threshold_at_eer)
        """
        if not self.scores or not self.labels:
            return 0.0, 0.0
            
        fpr, tpr, thresholds = roc_curve(self.labels, self.scores)
        fnr = 1 - tpr
        
        # Find threshold where FPR = FNR
        eer_idx = np.nanargmin(np.abs(fpr - fnr))
        eer = fpr[eer_idx]
        threshold = thresholds[eer_idx]
        
        return eer, threshold
        
    def compute_mindcf(self, c_miss: float = 1.0, c_fa: float = 1.0, p_target: float = 0.5) -> float:
        """Compute minimum Detection Cost Function (minDCF).
        
        Args:
            c_miss: Cost of miss (false negative)
            c_fa: Cost of false alarm (false positive)
            p_target: Prior probability of target
            
        Returns:
            Minimum DCF value
        """
        if not self.scores or not self.labels:
            return 0.0
            
        fpr, tpr, thresholds = roc_curve(self.labels, self.scores)
        fnr = 1 - tpr
        
        # Compute DCF for each threshold
        dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
        
        return np.min(dcf)
        
    def compute_roc_auc(self) -> float:
        """Compute ROC AUC score.
        
        Returns:
            ROC AUC score
        """
        if not self.scores or not self.labels:
            return 0.0
            
        return roc_auc_score(self.labels, self.scores)
        
    def compute_accuracy(self, threshold: Optional[float] = None) -> float:
        """Compute accuracy.
        
        Args:
            threshold: Decision threshold (if None, uses 0.5)
            
        Returns:
            Accuracy score
        """
        if not self.predictions or not self.labels:
            return 0.0
            
        if threshold is not None:
            # Convert scores to binary predictions using threshold
            binary_preds = (np.array(self.scores) >= threshold).astype(int)
            return accuracy_score(self.labels, binary_preds)
        else:
            return accuracy_score(self.labels, self.predictions)
            
    def compute_precision_recall_f1(self, threshold: Optional[float] = None) -> Tuple[float, float, float]:
        """Compute precision, recall, and F1 score.
        
        Args:
            threshold: Decision threshold (if None, uses predictions)
            
        Returns:
            Tuple of (precision, recall, f1)
        """
        if not self.predictions or not self.labels:
            return 0.0, 0.0, 0.0
            
        if threshold is not None:
            binary_preds = (np.array(self.scores) >= threshold).astype(int)
            precision = precision_score(self.labels, binary_preds, zero_division=0)
            recall = recall_score(self.labels, binary_preds, zero_division=0)
            f1 = f1_score(self.labels, binary_preds, zero_division=0)
        else:
            precision = precision_score(self.labels, self.predictions, zero_division=0)
            recall = recall_score(self.labels, self.predictions, zero_division=0)
            f1 = f1_score(self.labels, self.predictions, zero_division=0)
            
        return precision, recall, f1
        
    def plot_roc_curve(self, save_path: Optional[str] = None) -> plt.Figure:
        """Plot ROC curve.
        
        Args:
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        if not self.scores or not self.labels:
            return None
            
        fpr, tpr, thresholds = roc_curve(self.labels, self.scores)
        auc = self.compute_roc_auc()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
        
    def plot_det_curve(self, save_path: Optional[str] = None) -> plt.Figure:
        """Plot DET (Detection Error Tradeoff) curve.
        
        Args:
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        if not self.scores or not self.labels:
            return None
            
        fpr, tpr, thresholds = roc_curve(self.labels, self.scores)
        fnr = 1 - tpr
        
        # Convert to log scale for DET curve
        fpr_log = np.maximum(fpr, 1e-6)
        fnr_log = np.maximum(fnr, 1e-6)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr_log, fnr_log, color='darkorange', lw=2, label='DET curve')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('False Negative Rate')
        ax.set_title('Detection Error Tradeoff (DET) Curve')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
        
    def get_summary(self) -> Dict[str, float]:
        """Get summary of all metrics.
        
        Returns:
            Dictionary with all computed metrics
        """
        eer, threshold_eer = self.compute_eer()
        mindcf = self.compute_mindcf()
        roc_auc = self.compute_roc_auc()
        accuracy = self.compute_accuracy()
        precision, recall, f1 = self.compute_precision_recall_f1()
        
        return {
            "eer": eer,
            "threshold_eer": threshold_eer,
            "mindcf": mindcf,
            "roc_auc": roc_auc,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
        
    def print_summary(self):
        """Print formatted summary of metrics."""
        summary = self.get_summary()
        
        print("=" * 50)
        print("BIOMETRIC VERIFICATION METRICS")
        print("=" * 50)
        print(f"Equal Error Rate (EER):     {summary['eer']:.4f}")
        print(f"Threshold at EER:          {summary['threshold_eer']:.4f}")
        print(f"Minimum DCF:               {summary['mindcf']:.4f}")
        print(f"ROC AUC:                   {summary['roc_auc']:.4f}")
        print(f"Accuracy:                  {summary['accuracy']:.4f}")
        print(f"Precision:                 {summary['precision']:.4f}")
        print(f"Recall:                    {summary['recall']:.4f}")
        print(f"F1 Score:                  {summary['f1']:.4f}")
        print("=" * 50)

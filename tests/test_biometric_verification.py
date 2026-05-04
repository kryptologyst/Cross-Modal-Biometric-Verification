"""Unit tests for biometric verification system."""

import pytest
import torch
import numpy as np
from pathlib import Path

from src.encoders.face_encoder import FaceEncoder
from src.encoders.voice_encoder import VoiceEncoder
from src.fusion.cross_modal_fusion import CrossModalFusion
from src.decoders.biometric_classifier import BiometricClassifier
from src.models.biometric_verification import BiometricVerificationModel
from src.eval.biometric_metrics import BiometricMetrics
from src.utils.training_utils import set_seed, get_device, count_parameters


class TestFaceEncoder:
    """Test face encoder functionality."""
    
    def test_face_encoder_initialization(self):
        """Test face encoder initialization."""
        encoder = FaceEncoder(name="facenet", pretrained=False, embedding_dim=512)
        assert encoder.name == "facenet"
        assert encoder.embedding_dim == 512
        
    def test_face_encoder_forward(self):
        """Test face encoder forward pass."""
        encoder = FaceEncoder(name="facenet", pretrained=False, embedding_dim=512)
        
        # Create dummy input
        batch_size = 2
        dummy_input = torch.randn(batch_size, 3, 160, 160)
        
        # Forward pass
        embeddings = encoder(dummy_input)
        
        assert embeddings.shape == (batch_size, 512)
        assert torch.allclose(torch.norm(embeddings, dim=1), torch.ones(batch_size), atol=1e-6)


class TestVoiceEncoder:
    """Test voice encoder functionality."""
    
    def test_voice_encoder_initialization(self):
        """Test voice encoder initialization."""
        encoder = VoiceEncoder(name="wav2vec2", pretrained="facebook/wav2vec2-base", embedding_dim=768)
        assert encoder.name == "wav2vec2"
        assert encoder.embedding_dim == 768
        
    def test_voice_encoder_forward(self):
        """Test voice encoder forward pass."""
        encoder = VoiceEncoder(name="wav2vec2", pretrained="facebook/wav2vec2-base", embedding_dim=768)
        
        # Create dummy input
        batch_size = 2
        seq_len = 16000  # 1 second at 16kHz
        dummy_input = torch.randn(batch_size, seq_len)
        
        # Forward pass
        embeddings = encoder(dummy_input)
        
        assert embeddings.shape == (batch_size, 768)
        assert torch.allclose(torch.norm(embeddings, dim=1), torch.ones(batch_size), atol=1e-6)


class TestCrossModalFusion:
    """Test cross-modal fusion functionality."""
    
    def test_concat_fusion(self):
        """Test concatenation fusion."""
        fusion = CrossModalFusion(method="concat", face_dim=512, voice_dim=768, hidden_dim=256)
        
        face_embeddings = torch.randn(2, 512)
        voice_embeddings = torch.randn(2, 768)
        
        fused = fusion(face_embeddings, voice_embeddings)
        assert fused.shape == (2, 256)
        
    def test_attention_fusion(self):
        """Test attention fusion."""
        fusion = CrossModalFusion(method="attention", face_dim=512, voice_dim=768, hidden_dim=256)
        
        face_embeddings = torch.randn(2, 512)
        voice_embeddings = torch.randn(2, 768)
        
        fused = fusion(face_embeddings, voice_embeddings)
        assert fused.shape == (2, 256)
        
    def test_cross_attention_fusion(self):
        """Test cross-attention fusion."""
        fusion = CrossModalFusion(method="cross_attention", face_dim=512, voice_dim=768, hidden_dim=256)
        
        face_embeddings = torch.randn(2, 512)
        voice_embeddings = torch.randn(2, 768)
        
        fused = fusion(face_embeddings, voice_embeddings)
        assert fused.shape == (2, 256)


class TestBiometricClassifier:
    """Test biometric classifier functionality."""
    
    def test_classifier_initialization(self):
        """Test classifier initialization."""
        classifier = BiometricClassifier(input_dim=256, hidden_dims=[512, 256, 128], num_classes=2)
        assert classifier.num_classes == 2
        
    def test_classifier_forward(self):
        """Test classifier forward pass."""
        classifier = BiometricClassifier(input_dim=256, hidden_dims=[512, 256, 128], num_classes=2)
        
        batch_size = 4
        dummy_input = torch.randn(batch_size, 256)
        
        logits = classifier(dummy_input)
        assert logits.shape == (batch_size, 2)
        
        probabilities = classifier.predict_proba(dummy_input)
        assert probabilities.shape == (batch_size, 2)
        assert torch.allclose(probabilities.sum(dim=1), torch.ones(batch_size), atol=1e-6)
        
        predictions = classifier.predict(dummy_input)
        assert predictions.shape == (batch_size,)
        assert torch.all((predictions >= 0) & (predictions <= 1))


class TestBiometricVerificationModel:
    """Test main biometric verification model."""
    
    def test_model_initialization(self):
        """Test model initialization."""
        face_encoder = FaceEncoder(name="facenet", pretrained=False, embedding_dim=512)
        voice_encoder = VoiceEncoder(name="wav2vec2", pretrained="facebook/wav2vec2-base", embedding_dim=768)
        fusion = CrossModalFusion(method="concat", face_dim=512, voice_dim=768, hidden_dim=256)
        classifier = BiometricClassifier(input_dim=256, hidden_dims=[512, 256, 128], num_classes=2)
        
        model = BiometricVerificationModel(face_encoder, voice_encoder, fusion, classifier)
        
        assert model is not None
        assert hasattr(model, 'face_encoder')
        assert hasattr(model, 'voice_encoder')
        assert hasattr(model, 'fusion')
        assert hasattr(model, 'classifier')
        
    def test_model_forward(self):
        """Test model forward pass."""
        face_encoder = FaceEncoder(name="facenet", pretrained=False, embedding_dim=512)
        voice_encoder = VoiceEncoder(name="wav2vec2", pretrained="facebook/wav2vec2-base", embedding_dim=768)
        fusion = CrossModalFusion(method="concat", face_dim=512, voice_dim=768, hidden_dim=256)
        classifier = BiometricClassifier(input_dim=256, hidden_dims=[512, 256, 128], num_classes=2)
        
        model = BiometricVerificationModel(face_encoder, voice_encoder, fusion, classifier)
        
        batch_size = 2
        face_images = torch.randn(batch_size, 3, 160, 160)
        voice_audio = torch.randn(batch_size, 16000)
        
        outputs = model(face_images, voice_audio)
        
        assert 'face_embeddings' in outputs
        assert 'voice_embeddings' in outputs
        assert 'fused_embeddings' in outputs
        assert 'logits' in outputs
        assert 'probabilities' in outputs
        
        assert outputs['face_embeddings'].shape == (batch_size, 512)
        assert outputs['voice_embeddings'].shape == (batch_size, 768)
        assert outputs['fused_embeddings'].shape == (batch_size, 256)
        assert outputs['logits'].shape == (batch_size, 2)
        assert outputs['probabilities'].shape == (batch_size, 2)
        
    def test_verify_identity(self):
        """Test identity verification."""
        face_encoder = FaceEncoder(name="facenet", pretrained=False, embedding_dim=512)
        voice_encoder = VoiceEncoder(name="wav2vec2", pretrained="facebook/wav2vec2-base", embedding_dim=768)
        fusion = CrossModalFusion(method="concat", face_dim=512, voice_dim=768, hidden_dim=256)
        classifier = BiometricClassifier(input_dim=256, hidden_dims=[512, 256, 128], num_classes=2)
        
        model = BiometricVerificationModel(face_encoder, voice_encoder, fusion, classifier)
        
        batch_size = 2
        face_images = torch.randn(batch_size, 3, 160, 160)
        voice_audio = torch.randn(batch_size, 16000)
        
        match_prob, prediction = model.verify_identity(face_images, voice_audio)
        
        assert match_prob.shape == (batch_size,)
        assert prediction.shape == (batch_size,)
        assert torch.all((match_prob >= 0) & (match_prob <= 1))
        assert torch.all((prediction >= 0) & (prediction <= 1))


class TestBiometricMetrics:
    """Test biometric evaluation metrics."""
    
    def test_metrics_initialization(self):
        """Test metrics initialization."""
        metrics = BiometricMetrics()
        assert metrics.predictions == []
        assert metrics.labels == []
        assert metrics.scores == []
        
    def test_metrics_update(self):
        """Test metrics update."""
        metrics = BiometricMetrics()
        
        predictions = torch.tensor([1, 0, 1, 0])
        labels = torch.tensor([1, 0, 1, 1])
        scores = torch.tensor([0.8, 0.3, 0.9, 0.4])
        
        metrics.update(predictions, labels, scores)
        
        assert len(metrics.predictions) == 4
        assert len(metrics.labels) == 4
        assert len(metrics.scores) == 4
        
    def test_metrics_computation(self):
        """Test metrics computation."""
        metrics = BiometricMetrics()
        
        # Add some test data
        predictions = torch.tensor([1, 0, 1, 0, 1])
        labels = torch.tensor([1, 0, 1, 1, 0])
        scores = torch.tensor([0.8, 0.3, 0.9, 0.4, 0.7])
        
        metrics.update(predictions, labels, scores)
        
        # Test individual metrics
        eer, threshold = metrics.compute_eer()
        assert 0 <= eer <= 1
        assert isinstance(threshold, float)
        
        mindcf = metrics.compute_mindcf()
        assert mindcf >= 0
        
        roc_auc = metrics.compute_roc_auc()
        assert 0 <= roc_auc <= 1
        
        accuracy = metrics.compute_accuracy()
        assert 0 <= accuracy <= 1
        
        precision, recall, f1 = metrics.compute_precision_recall_f1()
        assert 0 <= precision <= 1
        assert 0 <= recall <= 1
        assert 0 <= f1 <= 1


class TestTrainingUtils:
    """Test training utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Test that seed is set
        np.random.seed(42)
        torch.manual_seed(42)
        
        # Generate some random numbers
        np_rand = np.random.random()
        torch_rand = torch.rand(1).item()
        
        # Reset and generate again
        set_seed(42)
        np_rand2 = np.random.random()
        torch_rand2 = torch.rand(1).item()
        
        assert np_rand == np_rand2
        assert torch_rand == torch_rand2
        
    def test_get_device(self):
        """Test device selection."""
        device = get_device("auto")
        assert isinstance(device, torch.device)
        
        cpu_device = get_device("cpu")
        assert cpu_device.type == "cpu"
        
    def test_count_parameters(self):
        """Test parameter counting."""
        model = torch.nn.Linear(10, 5)
        param_count = count_parameters(model)
        assert param_count == 55  # 10*5 + 5 bias terms


if __name__ == "__main__":
    pytest.main([__file__])

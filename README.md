# Cross-Modal Biometric Verification

A research-ready implementation of cross-modal biometric verification combining face and voice recognition using deep learning.

## Overview

This project implements a sophisticated biometric verification system that combines facial features and voice characteristics to verify identity. The system uses state-of-the-art deep learning models including FaceNet for face recognition and Wav2Vec2 for voice processing, with advanced cross-modal fusion techniques.

## Features

- **Modern Architecture**: FaceNet + Wav2Vec2 with cross-modal fusion
- **Multiple Fusion Strategies**: Concatenation, Attention, Cross-Attention
- **Comprehensive Evaluation**: EER, minDCF, ROC curves, DET curves
- **Interactive Demo**: Streamlit web application
- **Production Ready**: Clean code, type hints, comprehensive documentation
- **Safety First**: Built-in disclaimers and safety considerations

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Cross-Modal-Biometric-Verification.git
cd Cross-Modal-Biometric-Verification

# Install dependencies
pip install -r requirements.txt

# Run the demo
streamlit run demo/app.py
```

### Basic Usage

```python
from src.models.biometric_verification import BiometricVerificationModel
from src.encoders.face_encoder import FaceEncoder
from src.encoders.voice_encoder import VoiceEncoder
from src.fusion.cross_modal_fusion import CrossModalFusion
from src.decoders.biometric_classifier import BiometricClassifier

# Initialize components
face_encoder = FaceEncoder(name="facenet", pretrained=True)
voice_encoder = VoiceEncoder(name="wav2vec2", pretrained="facebook/wav2vec2-base")
fusion = CrossModalFusion(method="concat")
classifier = BiometricClassifier()

# Create model
model = BiometricVerificationModel(face_encoder, voice_encoder, fusion, classifier)

# Verify identity
match_prob, prediction = model.verify_identity(face_image, voice_audio)
```

## Project Structure

```
├── src/                          # Source code
│   ├── encoders/                # Face and voice encoders
│   ├── fusion/                  # Cross-modal fusion modules
│   ├── decoders/                # Classification heads
│   ├── models/                  # Main model implementations
│   ├── data/                    # Data loading and preprocessing
│   ├── eval/                    # Evaluation metrics
│   ├── viz/                     # Visualization utilities
│   └── utils/                   # Training utilities
├── configs/                     # Configuration files
├── data/                        # Data directory
├── scripts/                     # Training and evaluation scripts
├── demo/                        # Streamlit demo application
├── tests/                       # Unit tests
├── assets/                      # Generated assets and plots
└── requirements.txt             # Python dependencies
```

## Configuration

The system uses YAML configuration files for easy customization:

```yaml
# configs/config.yaml
model:
  face_encoder:
    name: "facenet"
    pretrained: true
    embedding_dim: 512
    
  voice_encoder:
    name: "wav2vec2"
    pretrained: "facebook/wav2vec2-base"
    embedding_dim: 768
    
  fusion:
    method: "concat"  # concat, attention, cross_attention
    
train:
  batch_size: 32
  num_epochs: 100
  learning_rate: 1e-4
```

## Training

### Prepare Data

The system expects data in the following format:

```
data/
├── images/                      # Face images
├── audio/                       # Voice recordings
└── annotations.json            # Data annotations
```

Sample annotations format:
```json
[
  {
    "face_image": "person_001_face.jpg",
    "voice_audio": "person_001_voice.wav",
    "label": 1,
    "person_id": "person_001",
    "split": "train"
  }
]
```

### Train Model

```bash
# Train with default configuration
python scripts/train.py --config configs/config.yaml

# Resume from checkpoint
python scripts/train.py --config configs/config.yaml --resume checkpoints/best_model.pt
```

### Evaluation

```bash
# Evaluate on test set
python scripts/evaluate.py --config configs/config.yaml --checkpoint checkpoints/best_model.pt
```

## Demo Application

The Streamlit demo provides an interactive interface for biometric verification:

```bash
streamlit run demo/app.py
```

Features:
- Upload face images and voice recordings
- Real-time verification results
- Confidence scores and visualizations
- Model architecture inspection
- Performance metrics display

## Evaluation Metrics

The system provides comprehensive biometric evaluation metrics:

- **EER (Equal Error Rate)**: Primary biometric metric
- **minDCF (minimum Detection Cost Function)**: Cost-sensitive evaluation
- **ROC AUC**: Area under ROC curve
- **Accuracy, Precision, Recall, F1**: Standard classification metrics
- **ROC/DET Curves**: Visualization of performance

## Model Architecture

### Face Encoder (FaceNet)
- Pre-trained on VGGFace2 dataset
- 512-dimensional face embeddings
- MTCNN for face detection and alignment
- L2 normalization for robust comparisons

### Voice Encoder (Wav2Vec2)
- Pre-trained Wav2Vec2 base model
- 768-dimensional voice embeddings
- Automatic speech recognition features
- Temporal pooling for fixed-length representations

### Cross-Modal Fusion
- **Concatenation**: Simple concatenation + MLP
- **Attention**: Self-attention over modalities
- **Cross-Attention**: Bidirectional attention between modalities

### Classifier
- Multi-layer perceptron
- Batch normalization and dropout
- Binary classification (match/no-match)

## Safety and Ethics

### Important Disclaimers

⚠️ **This system is for research and educational purposes only.**

- NOT intended for production biometric verification
- Results should not be used for security or identification purposes
- Always obtain proper consent before processing biometric data
- Includes appropriate safety considerations and disclaimers

### Privacy Considerations

- No data is stored or transmitted
- All processing is done locally
- Face blurring options available
- Consent verification built into demo

## Development

### Code Quality

- Type hints throughout
- Google/NumPy docstring format
- Black code formatting
- Ruff linting
- Comprehensive unit tests

### Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src
```

### Code Formatting

```bash
# Format code
black src/ scripts/ demo/

# Lint code
ruff check src/ scripts/ demo/
```

## Performance

### Model Performance (Example)

| Metric | Value |
|--------|-------|
| EER | 0.023 |
| minDCF | 0.015 |
| ROC AUC | 0.987 |
| Accuracy | 0.945 |

### Computational Requirements

- **GPU**: CUDA-compatible GPU recommended
- **RAM**: 8GB+ recommended
- **Storage**: 2GB+ for models and data
- **Python**: 3.10+

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{cross_modal_biometric_verification,
  title={Cross-Modal Biometric Verification},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Cross-Modal-Biometric-Verification}
}
```

## Acknowledgments

- FaceNet implementation: [facenet-pytorch](https://github.com/timesler/facenet-pytorch)
- Wav2Vec2: [Hugging Face Transformers](https://huggingface.co/transformers/)
- Streamlit: [Streamlit](https://streamlit.io/)

## Contact

For questions or support, please open an issue on GitHub or contact [github.com/kryptologyst](https://github.com/kryptologyst).

---

**Disclaimer**: This is a research/educational demonstration. Not intended for production use. Always obtain proper consent before processing biometric data.
# Cross-Modal-Biometric-Verification

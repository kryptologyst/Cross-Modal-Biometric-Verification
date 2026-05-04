#!/usr/bin/env python3
"""Setup script for Cross-Modal Biometric Verification project."""

import os
import sys
import subprocess
import argparse
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    if sys.version_info < (3, 10):
        print("❌ Python 3.10+ is required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} is compatible")
    return True


def install_dependencies():
    """Install project dependencies."""
    print("📦 Installing dependencies...")
    
    # Check if requirements.txt exists
    if not Path("requirements.txt").exists():
        print("❌ requirements.txt not found")
        return False
    
    # Install dependencies
    return run_command("pip install -r requirements.txt", "Installing Python packages")


def create_directories():
    """Create necessary directories."""
    print("📁 Creating directory structure...")
    
    directories = [
        "data/images",
        "data/audio", 
        "data/annotations",
        "logs",
        "checkpoints",
        "assets",
        "assets/generated"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        
    # Create .gitkeep files
    (Path("data/images") / ".gitkeep").touch()
    (Path("data/audio") / ".gitkeep").touch()
    
    print("✅ Directory structure created")
    return True


def create_sample_data():
    """Create sample data for testing."""
    print("🎭 Creating sample data...")
    
    try:
        from src.data.biometric_dataset import create_sample_annotations
        
        # Create sample annotations
        annotations_file = create_sample_annotations("data", num_samples=100)
        print(f"✅ Sample annotations created: {annotations_file}")
        
        return True
    except Exception as e:
        print(f"❌ Failed to create sample data: {e}")
        return False


def run_tests():
    """Run unit tests."""
    print("🧪 Running tests...")
    
    if not Path("tests").exists():
        print("⚠️  No tests directory found, skipping tests")
        return True
        
    return run_command("python -m pytest tests/ -v", "Running unit tests")


def check_model_download():
    """Check if models can be downloaded."""
    print("🤖 Checking model downloads...")
    
    try:
        # Try to import and initialize models
        from src.encoders.face_encoder import FaceEncoder
        from src.encoders.voice_encoder import VoiceEncoder
        
        print("📥 Downloading FaceNet model...")
        face_encoder = FaceEncoder(name="facenet", pretrained=True, embedding_dim=512)
        
        print("📥 Downloading Wav2Vec2 model...")
        voice_encoder = VoiceEncoder(name="wav2vec2", pretrained="facebook/wav2vec2-base", embedding_dim=768)
        
        print("✅ Models downloaded successfully")
        return True
        
    except Exception as e:
        print(f"❌ Model download failed: {e}")
        print("⚠️  You may need to download models manually or check your internet connection")
        return False


def setup_demo():
    """Set up the demo application."""
    print("🎮 Setting up demo application...")
    
    if not Path("demo/app.py").exists():
        print("❌ Demo application not found")
        return False
        
    print("✅ Demo application is ready")
    print("🚀 To run the demo: streamlit run demo/app.py")
    return True


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup Cross-Modal Biometric Verification project")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running tests")
    parser.add_argument("--skip-models", action="store_true", help="Skip model downloads")
    parser.add_argument("--skip-demo", action="store_true", help="Skip demo setup")
    
    args = parser.parse_args()
    
    print("🔐 Cross-Modal Biometric Verification Setup")
    print("=" * 50)
    
    success = True
    
    # Check Python version
    if not check_python_version():
        success = False
    
    # Create directories
    if not create_directories():
        success = False
    
    # Install dependencies
    if not install_dependencies():
        success = False
    
    # Create sample data
    if not create_sample_data():
        success = False
    
    # Check model downloads
    if not args.skip_models and not check_model_download():
        success = False
    
    # Run tests
    if not args.skip_tests and not run_tests():
        success = False
    
    # Setup demo
    if not args.skip_demo and not setup_demo():
        success = False
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 Setup completed successfully!")
        print("\n📋 Next steps:")
        print("1. Run the demo: streamlit run demo/app.py")
        print("2. Train a model: python scripts/train.py --config configs/config.yaml")
        print("3. Evaluate: python scripts/evaluate.py --config configs/config.yaml --checkpoint checkpoints/best_model.pt")
        print("\n📚 Read the README.md for more information")
    else:
        print("❌ Setup completed with errors")
        print("Please check the error messages above and fix any issues")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

"""Utility functions for training and evaluation."""

import torch
import random
import numpy as np
import logging
import os
from pathlib import Path
from typing import Optional, Union


def set_seed(seed: int = 42):
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_device(device: str = "auto") -> torch.device:
    """Get the appropriate device for computation.
    
    Args:
        device: Device specification ('auto', 'cuda', 'mps', 'cpu')
        
    Returns:
        PyTorch device
    """
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    return torch.device(device)


def setup_logging(level: str = "INFO", log_file: Optional[str] = None):
    """Set up logging configuration.
    
    Args:
        level: Logging level
        log_file: Optional log file path
    """
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Configure logging
    log_level = getattr(logging, level.upper())
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Set up root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    else:
        # Default log file
        file_handler = logging.FileHandler(log_dir / "training.log")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


def count_parameters(model: torch.nn.Module) -> int:
    """Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model_info(model: torch.nn.Module, save_path: str):
    """Save model information to file.
    
    Args:
        model: PyTorch model
        save_path: Path to save model info
    """
    info = {
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": count_parameters(model),
        "model_name": model.__class__.__name__,
        "model_config": getattr(model, 'config', None)
    }
    
    with open(save_path, 'w') as f:
        import json
        json.dump(info, f, indent=2)


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> dict:
    """Load model checkpoint.
    
    Args:
        model: PyTorch model
        checkpoint_path: Path to checkpoint
        device: Device to load on
        
    Returns:
        Checkpoint dictionary
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return checkpoint


def create_directory_structure(base_dir: str):
    """Create the standard directory structure for the project.
    
    Args:
        base_dir: Base directory path
    """
    base_path = Path(base_dir)
    
    directories = [
        "src/encoders",
        "src/fusion", 
        "src/decoders",
        "src/models",
        "src/data",
        "src/losses",
        "src/eval",
        "src/viz",
        "src/utils",
        "configs/model",
        "configs/train",
        "configs/eval",
        "configs/demo",
        "data/images",
        "data/audio",
        "data/annotations",
        "scripts",
        "notebooks",
        "tests",
        "assets",
        "demo",
        "logs",
        "checkpoints"
    ]
    
    for directory in directories:
        (base_path / directory).mkdir(parents=True, exist_ok=True)
        
    # Create __init__.py files
    init_files = [
        "src/__init__.py",
        "src/encoders/__init__.py",
        "src/fusion/__init__.py",
        "src/decoders/__init__.py",
        "src/models/__init__.py",
        "src/data/__init__.py",
        "src/losses/__init__.py",
        "src/eval/__init__.py",
        "src/viz/__init__.py",
        "src/utils/__init__.py"
    ]
    
    for init_file in init_files:
        (base_path / init_file).touch()


def format_time(seconds: float) -> str:
    """Format time in seconds to human-readable format.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def get_model_size(model: torch.nn.Module) -> str:
    """Get model size in MB.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size string
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
        
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
        
    size_all_mb = (param_size + buffer_size) / 1024**2
    return f"{size_all_mb:.2f} MB"


def validate_config(config: dict) -> bool:
    """Validate configuration dictionary.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if valid, False otherwise
    """
    required_keys = [
        "data", "model", "train", "eval", "demo"
    ]
    
    for key in required_keys:
        if key not in config:
            logging.error(f"Missing required config key: {key}")
            return False
            
    return True


def setup_tensorboard(log_dir: str = "logs/tensorboard"):
    """Set up TensorBoard logging.
    
    Args:
        log_dir: TensorBoard log directory
        
    Returns:
        TensorBoard SummaryWriter
    """
    from torch.utils.tensorboard import SummaryWriter
    
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    return SummaryWriter(log_dir=str(log_path))


def log_model_graph(writer, model: torch.nn.Module, input_size: tuple):
    """Log model graph to TensorBoard.
    
    Args:
        writer: TensorBoard SummaryWriter
        model: PyTorch model
        input_size: Input tensor size
    """
    try:
        # Create dummy inputs
        dummy_face = torch.randn(1, 3, *input_size[2:])
        dummy_voice = torch.randn(1, input_size[1])
        
        # Log graph
        writer.add_graph(model, (dummy_face, dummy_voice))
        writer.flush()
        
    except Exception as e:
        logging.warning(f"Could not log model graph: {e}")


def compute_gradient_norm(model: torch.nn.Module) -> float:
    """Compute gradient norm for monitoring training.
    
    Args:
        model: PyTorch model
        
    Returns:
        Gradient norm
    """
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    return total_norm


def early_stopping(patience: int, min_delta: float = 0.0):
    """Early stopping utility.
    
    Args:
        patience: Number of epochs to wait
        min_delta: Minimum change to qualify as improvement
        
    Returns:
        Early stopping callback
    """
    class EarlyStopping:
        def __init__(self, patience=patience, min_delta=min_delta):
            self.patience = patience
            self.min_delta = min_delta
            self.counter = 0
            self.best_score = None
            
        def __call__(self, score):
            if self.best_score is None:
                self.best_score = score
            elif score < self.best_score + self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    return True
            else:
                self.best_score = score
                self.counter = 0
            return False
            
    return EarlyStopping()

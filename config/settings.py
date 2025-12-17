import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base configuration
BASE_DIR = Path(__file__).parent.parent

# API Keys
LIGHTRICKS_API_KEY = os.getenv("LIGHTRICKS_API_KEY")
LIGHTRICKS_API_URL = os.getenv("LIGHTRICKS_API_URL", "https://api.lightricks.com/v1")
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
HUGGINGFACE_TTS_MODEL = os.getenv("HUGGINGFACE_TTS_MODEL", "microsoft/speecht5_tts")
HUGGINGFACE_SUMMARY_MODEL = os.getenv("HUGGINGFACE_SUMMARY_MODEL", "gogamza/kobart-base-v2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Server Configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))
DEBUG = os.getenv("DEBUG", "False").lower() == "true"

# Output Configuration
OUTPUT_DIR = os.getenv("OUTPUT_DIR", str(BASE_DIR / "outputs"))
LOG_DIR = os.getenv("LOG_DIR", str(BASE_DIR / "logs"))

# Create directories if they don't exist
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

# TTS Configuration
TTS_SAMPLE_RATE = 22050
TTS_LANGUAGE = "en"

# Video Configuration
VIDEO_QUALITY = "1080p"
VIDEO_FPS = 30
VIDEO_DURATION = 60  # seconds

# Model Configuration
# CUDA 사용 가능 여부 확인 후 디바이스 설정
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() and os.getenv("DEVICE", "auto") != "cpu" else "cpu"
except ImportError:
    DEVICE = "cpu"

# 환경 변수로 강제 설정 가능
if os.getenv("DEVICE") in ["cpu", "cuda"]:
    DEVICE = os.getenv("DEVICE")

TORCH_DTYPE = "float16" if os.getenv("TORCH_DTYPE", "float16") else "float32"

class Config:
    """Base configuration"""
    ENV = os.getenv("ENV", "development")
    DEBUG = DEBUG
    TESTING = False

class DevelopmentConfig(Config):
    """Development configuration"""
    ENV = "development"
    DEBUG = True

class ProductionConfig(Config):
    """Production configuration"""
    ENV = "production"
    DEBUG = False

class TestingConfig(Config):
    """Testing configuration"""
    ENV = "testing"
    TESTING = True
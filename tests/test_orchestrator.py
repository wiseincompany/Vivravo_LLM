import pytest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import VideoGenerator
from config import OUTPUT_DIR

class TestVideoGenerator:
    """Test suite for VideoGenerator"""

    @pytest.fixture
    def generator(self):
        """Initialize VideoGenerator"""
        return VideoGenerator()

    def test_initialization(self, generator):
        """Test VideoGenerator initialization"""
        assert generator is not None
        assert generator.tts_engine is not None
        assert generator.lightricks_client is not None
        assert generator.prompt_generator is not None

    def test_prompt_generation(self, generator):
        """Test prompt generation"""
        topic = "Test Topic"
        prompt = generator.prompt_generator.generate_video_prompt(
            topic=topic,
            style="cinematic",
            duration=60
        )

        assert prompt is not None
        assert len(prompt) > 0
        assert isinstance(prompt, str)

    def test_audio_script_generation(self, generator):
        """Test audio script generation"""
        topic = "Test Topic"
        script = generator.prompt_generator.generate_audio_script(
            topic=topic,
            duration=60,
            tone="professional"
        )

        assert script is not None
        assert len(script) > 0
        assert isinstance(script, str)

    def test_output_directory_creation(self, generator):
        """Test output directory creation"""
        output_path = Path(OUTPUT_DIR)
        assert output_path.exists()
        assert output_path.is_dir()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
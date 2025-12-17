"""
Example usage of Vivravo Lightricks Video Generator

This script demonstrates how to use the VideoGenerator directly
without the FastAPI server.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import VideoGenerator
from utils.logger import logger

def example_complete_video():
    """Generate complete video with audio"""
    logger.info("Example: Generate Complete Video with Audio")
    logger.info("="*60)

    try:
        # Initialize generator
        generator = VideoGenerator()

        # Generate complete video
        result = generator.generate_complete_video(
            topic="The Future of Artificial Intelligence",
            video_style="cinematic",
            audio_tone="professional",
            duration=60,
            wait_for_completion=False  # Set to True to wait for completion
        )

        logger.info(f"Generation Result: {result}")
        logger.info(f"Task ID: {result.get('lightricks_task_id')}")
        logger.info(f"Session Directory: {result.get('session_dir')}")

        return result

    except Exception as e:
        logger.error(f"Error in example_complete_video: {str(e)}")
        return None

def example_video_only():
    """Generate video only"""
    logger.info("Example: Generate Video Only")
    logger.info("="*60)

    try:
        generator = VideoGenerator()

        result = generator.generate_video_only(
            topic="Sustainable Energy Solutions",
            video_style="documentary",
            duration=30,
            wait_for_completion=False
        )

        logger.info(f"Generation Result: {result}")
        return result

    except Exception as e:
        logger.error(f"Error in example_video_only: {str(e)}")
        return None

def example_audio_only():
    """Generate audio only"""
    logger.info("Example: Generate Audio Only")
    logger.info("="*60)

    try:
        generator = VideoGenerator()

        script = """
        Welcome to the world of artificial intelligence.
        Today, we're exploring how AI is transforming industries worldwide.
        From healthcare to finance, AI is making a real difference.
        Join us as we discover the possibilities and challenges ahead.
        """

        result = generator.generate_audio_only(script=script)

        logger.info(f"Generation Result: {result}")
        logger.info(f"Audio File: {result.get('audio_file')}")
        logger.info(f"Duration: {result.get('duration')}s")

        return result

    except Exception as e:
        logger.error(f"Error in example_audio_only: {str(e)}")
        return None

def example_check_status(task_id: str):
    """Check video generation status"""
    logger.info(f"Example: Check Video Status for Task {task_id}")
    logger.info("="*60)

    try:
        generator = VideoGenerator()

        status = generator.check_video_status(task_id)

        logger.info(f"Status Result: {status}")
        return status

    except Exception as e:
        logger.error(f"Error checking status: {str(e)}")
        return None

def example_download_video(task_id: str, output_path: str = None):
    """Download completed video"""
    logger.info(f"Example: Download Video for Task {task_id}")
    logger.info("="*60)

    try:
        generator = VideoGenerator()

        video_path = generator.download_generated_video(task_id, output_path)

        logger.info(f"Video Downloaded: {video_path}")
        return video_path

    except Exception as e:
        logger.error(f"Error downloading video: {str(e)}")
        return None

if __name__ == "__main__":
    logger.info("\n" + "="*60)
    logger.info("Vivravo Lightricks Video Generator - Usage Examples")
    logger.info("="*60 + "\n")

    # Example 1: Generate complete video
    logger.info("Running Example 1: Complete Video Generation")
    result1 = example_complete_video()

    if result1 and "lightricks_task_id" in result1:
        task_id = result1["lightricks_task_id"]

        # Example 2: Check status
        logger.info("\n\nRunning Example 2: Check Video Status")
        example_check_status(task_id)

        # Example 3: Download video (after completion)
        # logger.info("\n\nRunning Example 3: Download Video")
        # example_download_video(task_id)

    # Example 4: Video only
    logger.info("\n\nRunning Example 4: Video Only Generation")
    example_video_only()

    # Example 5: Audio only
    logger.info("\n\nRunning Example 5: Audio Only Generation")
    example_audio_only()

    logger.info("\n" + "="*60)
    logger.info("Examples completed!")
    logger.info("="*60)
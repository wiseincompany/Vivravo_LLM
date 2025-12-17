import requests
import json
from pathlib import Path
from typing import Dict, Optional, List
from config import (
    LIGHTRICKS_API_KEY,
    LIGHTRICKS_API_URL,
    OUTPUT_DIR,
    VIDEO_QUALITY,
    VIDEO_FPS,
    VIDEO_DURATION
)
from utils.logger import logger

class LightricksClient:
    """Client for Lightricks LTX-Video API"""

    def __init__(self):
        """Initialize Lightricks API client"""
        self.api_key = LIGHTRICKS_API_KEY
        self.api_url = LIGHTRICKS_API_URL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        if not self.api_key:
            raise ValueError("LIGHTRICKS_API_KEY is not set in environment variables")

        logger.info("Lightricks API Client initialized")

    def generate_video(
        self,
        prompt: str,
        duration: int = VIDEO_DURATION,
        quality: str = VIDEO_QUALITY,
        fps: int = VIDEO_FPS,
        output_path: str = None
    ) -> Dict:
        """
        Generate short-form video using Lightricks LTX-Video

        Args:
            prompt: Text prompt for video generation
            duration: Video duration in seconds
            quality: Video quality (e.g., "1080p", "720p")
            fps: Frames per second
            output_path: Path to save output video

        Returns:
            dict: Response from API with video generation details
        """
        try:
            logger.info(f"Generating video with prompt: {prompt[:50]}...")

            payload = {
                "prompt": prompt,
                "duration": duration,
                "quality": quality,
                "fps": fps,
                "format": "mp4"
            }

            response = requests.post(
                f"{self.api_url}/generate",
                headers=self.headers,
                json=payload,
                timeout=300
            )

            response.raise_for_status()
            result = response.json()

            logger.info(f"Video generation successful. Task ID: {result.get('task_id')}")
            return result

        except requests.exceptions.RequestException as e:
            logger.error(f"Error generating video: {str(e)}")
            raise

    def get_video_status(self, task_id: str) -> Dict:
        """
        Get status of video generation task

        Args:
            task_id: Task ID from video generation

        Returns:
            dict: Status information
        """
        try:
            response = requests.get(
                f"{self.api_url}/status/{task_id}",
                headers=self.headers,
                timeout=30
            )

            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as e:
            logger.error(f"Error getting video status: {str(e)}")
            raise

    def download_video(self, task_id: str, output_path: str = None) -> str:
        """
        Download generated video

        Args:
            task_id: Task ID from video generation
            output_path: Path to save video file

        Returns:
            str: Path to downloaded video
        """
        try:
            logger.info(f"Downloading video for task: {task_id}")

            # Get status to get download URL
            status = self.get_video_status(task_id)

            if status.get("status") != "completed":
                raise Exception(f"Video generation not completed. Status: {status.get('status')}")

            download_url = status.get("download_url")
            if not download_url:
                raise Exception("No download URL available")

            # Download video
            response = requests.get(download_url, timeout=300)
            response.raise_for_status()

            # Save to file
            if output_path is None:
                output_path = Path(OUTPUT_DIR) / "videos" / f"video_{task_id}.mp4"
                output_path.parent.mkdir(parents=True, exist_ok=True)

            with open(output_path, "wb") as f:
                f.write(response.content)

            logger.info(f"Video saved to: {output_path}")
            return str(output_path)

        except Exception as e:
            logger.error(f"Error downloading video: {str(e)}")
            raise

    def generate_and_download(
        self,
        prompt: str,
        output_path: str = None,
        poll_interval: int = 10,
        max_wait_time: int = 600
    ) -> str:
        """
        Generate video and wait for completion with polling

        Args:
            prompt: Text prompt for video generation
            output_path: Path to save video
            poll_interval: Seconds between status checks
            max_wait_time: Maximum seconds to wait

        Returns:
            str: Path to downloaded video
        """
        import time

        try:
            # Generate video
            result = self.generate_video(prompt, output_path=output_path)
            task_id = result.get("task_id")

            logger.info(f"Polling for video completion (max wait: {max_wait_time}s)...")

            # Poll for completion
            start_time = time.time()
            while time.time() - start_time < max_wait_time:
                status = self.get_video_status(task_id)
                current_status = status.get("status")

                logger.info(f"Current status: {current_status}")

                if current_status == "completed":
                    logger.info("Video generation completed!")
                    return self.download_video(task_id, output_path)

                elif current_status == "failed":
                    raise Exception(f"Video generation failed: {status.get('error')}")

                time.sleep(poll_interval)

            raise Exception(f"Video generation timed out after {max_wait_time} seconds")

        except Exception as e:
            logger.error(f"Error in generate_and_download: {str(e)}")
            raise

    def list_models(self) -> List[Dict]:
        """Get list of available models"""
        try:
            response = requests.get(
                f"{self.api_url}/models",
                headers=self.headers,
                timeout=30
            )

            response.raise_for_status()
            return response.json().get("models", [])

        except requests.exceptions.RequestException as e:
            logger.error(f"Error getting models list: {str(e)}")
            raise
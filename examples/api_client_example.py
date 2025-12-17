"""
Example API Client for Vivravo Lightricks FastAPI Server

This script demonstrates how to interact with the FastAPI server
using HTTP requests.
"""

import requests
import json
import time
from typing import Dict, Optional

class VivrevoAPIClient:
    """Client for Vivravo Lightricks API"""

    def __init__(self, base_url: str = "http://localhost:8000"):
        """Initialize API client"""
        self.base_url = base_url
        self.session = requests.Session()

    def health_check(self) -> Dict:
        """Check API health"""
        try:
            response = self.session.get(f"{self.base_url}/health")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error: {str(e)}")
            return None

    def get_info(self) -> Dict:
        """Get API information"""
        try:
            response = self.session.get(f"{self.base_url}/api/v1/info")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error: {str(e)}")
            return None

    def generate_complete_video(
        self,
        topic: str,
        video_style: str = "cinematic",
        audio_tone: str = "professional",
        duration: int = 60,
        wait_for_completion: bool = False
    ) -> Dict:
        """Generate complete video with audio"""
        try:
            payload = {
                "topic": topic,
                "video_style": video_style,
                "audio_tone": audio_tone,
                "duration": duration,
                "wait_for_completion": wait_for_completion
            }

            response = self.session.post(
                f"{self.base_url}/api/v1/generate-complete",
                json=payload
            )
            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as e:
            print(f"Error: {str(e)}")
            return None

    def generate_video_only(
        self,
        topic: str,
        video_style: str = "cinematic",
        duration: int = 60,
        wait_for_completion: bool = False
    ) -> Dict:
        """Generate video only"""
        try:
            payload = {
                "topic": topic,
                "video_style": video_style,
                "duration": duration,
                "wait_for_completion": wait_for_completion
            }

            response = self.session.post(
                f"{self.base_url}/api/v1/generate-video-only",
                json=payload
            )
            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as e:
            print(f"Error: {str(e)}")
            return None

    def generate_audio(
        self,
        script: str,
        output_file: Optional[str] = None
    ) -> Dict:
        """Generate audio from script"""
        try:
            payload = {
                "script": script,
                "output_file": output_file
            }

            response = self.session.post(
                f"{self.base_url}/api/v1/generate-audio",
                json=payload
            )
            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as e:
            print(f"Error: {str(e)}")
            return None

    def check_video_status(self, task_id: str) -> Dict:
        """Check video generation status"""
        try:
            payload = {"task_id": task_id}

            response = self.session.post(
                f"{self.base_url}/api/v1/video-status",
                json=payload
            )
            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as e:
            print(f"Error: {str(e)}")
            return None

    def download_video(self, task_id: str, output_path: str) -> bool:
        """Download generated video"""
        try:
            payload = {
                "task_id": task_id,
                "output_path": output_path
            }

            response = self.session.post(
                f"{self.base_url}/api/v1/download-video",
                json=payload,
                stream=True
            )
            response.raise_for_status()

            with open(output_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            print(f"Video downloaded to: {output_path}")
            return True

        except requests.exceptions.RequestException as e:
            print(f"Error: {str(e)}")
            return False

    def wait_for_video_completion(
        self,
        task_id: str,
        poll_interval: int = 10,
        max_wait_time: int = 600
    ) -> bool:
        """Wait for video generation to complete"""
        start_time = time.time()

        while time.time() - start_time < max_wait_time:
            status = self.check_video_status(task_id)

            if status is None:
                return False

            current_status = status.get("status")
            print(f"Status: {current_status}")

            if current_status == "completed":
                return True
            elif current_status == "failed":
                print(f"Generation failed: {status.get('error')}")
                return False

            time.sleep(poll_interval)

        print("Timeout waiting for video completion")
        return False

def main():
    """Example usage"""
    print("="*60)
    print("Vivravo Lightricks API Client Example")
    print("="*60 + "\n")

    # Initialize client
    client = VivrevoAPIClient()

    # Check health
    print("1. Checking API health...")
    health = client.health_check()
    if health:
        print(f"✓ API is healthy: {json.dumps(health, indent=2)}\n")
    else:
        print("✗ API is not available. Make sure the server is running.\n")
        return

    # Get API info
    print("2. Getting API information...")
    info = client.get_info()
    if info:
        print(f"✓ API Info:\n{json.dumps(info, indent=2)}\n")

    # Generate complete video
    print("3. Generating complete video with audio...")
    result = client.generate_complete_video(
        topic="The Future of Renewable Energy",
        video_style="cinematic",
        audio_tone="professional",
        duration=60,
        wait_for_completion=False
    )

    if result:
        print(f"✓ Generation started:\n{json.dumps(result, indent=2)}\n")

        task_id = result.get("lightricks_task_id")
        if task_id:
            # Check status
            print("4. Checking video status...")
            status = client.check_video_status(task_id)
            if status:
                print(f"✓ Status: {json.dumps(status, indent=2)}\n")

            # Wait for completion (optional)
            # print("5. Waiting for video completion...")
            # if client.wait_for_video_completion(task_id):
            #     print("✓ Video generation completed!")
            #     client.download_video(task_id, "./output_video.mp4")
            # else:
            #     print("✗ Video generation failed or timed out")
    else:
        print("✗ Failed to generate video\n")

    # Generate audio only
    print("6. Generating audio from script...")
    audio_result = client.generate_audio(
        script="Welcome to the future of technology. Join us as we explore the latest innovations."
    )

    if audio_result:
        print(f"✓ Audio generation result:\n{json.dumps(audio_result, indent=2)}\n")
    else:
        print("✗ Failed to generate audio\n")

    print("="*60)
    print("Example completed!")
    print("="*60)

if __name__ == "__main__":
    main()
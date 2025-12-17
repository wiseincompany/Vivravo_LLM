from pathlib import Path
from typing import Dict, Optional
import json
from datetime import datetime
from config import OUTPUT_DIR
from utils.logger import logger
from src.prompt_generator import PromptGenerator
# TTSEngine은 지연 로딩 (tensorflow 의존성 문제 방지)
# from src.tts_engine import TTSEngine
from src.lightricks_client import LightricksClient

class VideoGenerator:
    """Main orchestrator for generating short-form videos with audio"""

    def __init__(self):
        """Initialize all components"""
        logger.info("Initializing VideoGenerator orchestrator...")

        try:
            self.prompt_generator = PromptGenerator()
            logger.info("✓ PromptGenerator initialized")

            # TTSEngine 지연 로딩
            self.tts_engine = None
            try:
                from src.tts_engine import TTSEngine
                self.tts_engine = TTSEngine()
                logger.info("✓ TTSEngine initialized")
            except Exception as e:
                logger.warning(f"⚠️  TTSEngine initialization warning: {str(e)}")
                logger.info("TTS features may be limited")

            self.lightricks_client = LightricksClient()
            logger.info("✓ LightricksClient initialized")

            self.output_base = Path(OUTPUT_DIR)
            self.output_base.mkdir(parents=True, exist_ok=True)

            logger.info("VideoGenerator orchestrator ready")

        except Exception as e:
            logger.error(f"Failed to initialize VideoGenerator: {str(e)}")
            raise

    def generate_complete_video(
        self,
        topic: str,
        video_style: str = "cinematic",
        audio_tone: str = "professional",
        duration: int = 60,
        use_gpt: bool = True,
        wait_for_completion: bool = True
    ) -> Dict:
        """
        Generate complete short-form video with audio

        Args:
            topic: Video topic/theme
            video_style: Visual style (cinematic, animated, documentary)
            audio_tone: Voice tone (professional, casual, exciting)
            duration: Video duration in seconds
            use_gpt: Whether to use GPT for enhanced prompts
            wait_for_completion: Whether to wait for video generation

        Returns:
            dict: Generated video and audio information
        """
        try:
            logger.info("="*60)
            logger.info(f"Starting complete video generation for topic: {topic}")
            logger.info("="*60)

            # Create output session directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_dir = self.output_base / f"session_{timestamp}"
            session_dir.mkdir(parents=True, exist_ok=True)

            result = {
                "status": "processing",
                "timestamp": timestamp,
                "topic": topic,
                "session_dir": str(session_dir),
                "steps_completed": []
            }

            # Step 1: Generate Video Prompt
            logger.info("Step 1: Generating video prompt...")
            video_prompt = self.prompt_generator.generate_video_prompt(
                topic=topic,
                style=video_style,
                duration=duration
            )
            logger.info(f"✓ Video prompt generated:\n{video_prompt[:100]}...")
            result["video_prompt"] = video_prompt
            result["steps_completed"].append("video_prompt_generated")

            # Step 2: Generate Audio Script
            logger.info("Step 2: Generating audio script...")
            audio_script = self.prompt_generator.generate_audio_script(
                topic=topic,
                duration=duration,
                tone=audio_tone
            )
            logger.info(f"✓ Audio script generated:\n{audio_script[:100]}...")
            result["audio_script"] = audio_script
            result["steps_completed"].append("audio_script_generated")

            # Step 3: Generate Audio
            logger.info("Step 3: Synthesizing audio...")
            audio_file = session_dir / "audio.wav"
            audio_array, sample_rate, audio_path = self.tts_engine.synthesize(
                text=audio_script,
                output_path=str(audio_file)
            )
            logger.info(f"✓ Audio synthesized: {audio_path}")

            audio_duration = self.tts_engine.get_audio_duration(audio_path)
            logger.info(f"  Audio duration: {audio_duration:.2f}s")

            result["audio_file"] = audio_path
            result["audio_duration"] = audio_duration
            result["steps_completed"].append("audio_synthesized")

            # Step 4: Generate Video
            logger.info("Step 4: Generating video with Lightricks...")
            video_result = self.lightricks_client.generate_video(
                prompt=video_prompt,
                duration=duration,
                output_path=str(session_dir / "video.mp4")
            )
            logger.info(f"✓ Video generation started. Task ID: {video_result.get('task_id')}")

            result["lightricks_task_id"] = video_result.get("task_id")
            result["steps_completed"].append("video_generation_started")

            # Step 5: Wait for video completion and download (optional)
            if wait_for_completion:
                logger.info("Step 5: Waiting for video generation completion...")
                try:
                    video_file = session_dir / "video.mp4"
                    video_path = self.lightricks_client.generate_and_download(
                        prompt=video_prompt,
                        output_path=str(video_file),
                        poll_interval=10,
                        max_wait_time=600
                    )
                    logger.info(f"✓ Video generated: {video_path}")

                    result["video_file"] = video_path
                    result["steps_completed"].append("video_generated")
                    result["status"] = "completed"

                except Exception as e:
                    logger.warning(f"Video generation incomplete: {str(e)}")
                    logger.info("Video generation will continue in background. Check status using task_id.")
                    result["status"] = "pending_completion"
            else:
                logger.info("Skipping video download (async mode)")
                result["status"] = "pending_completion"

            # Save session metadata
            self._save_session_metadata(session_dir, result)

            logger.info("="*60)
            logger.info("Video generation process completed successfully")
            logger.info("="*60)

            return result

        except Exception as e:
            logger.error(f"Error in generate_complete_video: {str(e)}")
            result["status"] = "failed"
            result["error"] = str(e)
            return result

    def generate_video_only(
        self,
        topic: str,
        video_style: str = "cinematic",
        duration: int = 60,
        wait_for_completion: bool = True
    ) -> Dict:
        """Generate video only (without audio)"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_dir = self.output_base / f"video_only_{timestamp}"
            session_dir.mkdir(parents=True, exist_ok=True)

            logger.info(f"Generating video only for topic: {topic}")

            video_prompt = self.prompt_generator.generate_video_prompt(
                topic=topic,
                style=video_style,
                duration=duration
            )

            if wait_for_completion:
                video_path = self.lightricks_client.generate_and_download(
                    prompt=video_prompt,
                    output_path=str(session_dir / "video.mp4")
                )
                return {
                    "status": "completed",
                    "video_file": video_path,
                    "session_dir": str(session_dir)
                }
            else:
                result = self.lightricks_client.generate_video(
                    prompt=video_prompt,
                    duration=duration
                )
                return {
                    "status": "pending",
                    "task_id": result.get("task_id"),
                    "session_dir": str(session_dir)
                }

        except Exception as e:
            logger.error(f"Error generating video: {str(e)}")
            return {"status": "failed", "error": str(e)}

    def generate_audio_only(
        self,
        script: str,
        output_file: str = None
    ) -> Dict:
        """Generate audio only (from script)"""
        try:
            logger.info("Generating audio from script")

            # TTSEngine이 초기화되지 않았으면 실패 반환
            if self.tts_engine is None:
                error_msg = "TTSEngine is not initialized. Cannot generate audio."
                logger.error(error_msg)
                return {"status": "failed", "error": error_msg}

            if output_file is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_file = self.output_base / f"audio_{timestamp}.wav"

            audio_array, sample_rate, audio_path = self.tts_engine.synthesize(
                text=script,
                output_path=str(output_file)
            )

            duration = self.tts_engine.get_audio_duration(audio_path)

            return {
                "status": "completed",
                "audio_file": audio_path,
                "duration": duration,
                "sample_rate": sample_rate
            }

        except Exception as e:
            logger.error(f"Error generating audio: {str(e)}")
            return {"status": "failed", "error": str(e)}

    def check_video_status(self, task_id: str) -> Dict:
        """Check status of a video generation task"""
        try:
            status = self.lightricks_client.get_video_status(task_id)
            return status
        except Exception as e:
            logger.error(f"Error checking video status: {str(e)}")
            return {"status": "error", "error": str(e)}

    def download_generated_video(self, task_id: str, output_path: str = None) -> str:
        """Download a completed video"""
        try:
            return self.lightricks_client.download_video(task_id, output_path)
        except Exception as e:
            logger.error(f"Error downloading video: {str(e)}")
            raise

    def _save_session_metadata(self, session_dir: Path, metadata: Dict):
        """Save session metadata to JSON"""
        try:
            metadata_file = session_dir / "metadata.json"

            # Remove non-serializable objects
            metadata_copy = metadata.copy()
            if "audio_array" in metadata_copy:
                del metadata_copy["audio_array"]

            with open(metadata_file, "w") as f:
                json.dump(metadata_copy, f, indent=2)

            logger.info(f"Session metadata saved: {metadata_file}")

        except Exception as e:
            logger.error(f"Error saving session metadata: {str(e)}")
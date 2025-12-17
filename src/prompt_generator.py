from typing import Dict, List
import openai
from config import OPENAI_API_KEY
from utils.logger import logger

class PromptGenerator:
    """Generate video and audio prompts using LLM"""

    def __init__(self):
        """Initialize prompt generator"""
        self.api_key = OPENAI_API_KEY
        if self.api_key:
            openai.api_key = self.api_key
            logger.info("OpenAI API initialized")
        else:
            logger.warning("OPENAI_API_KEY not set. Using basic prompt generation.")

    def generate_video_prompt(
        self,
        topic: str,
        style: str = "cinematic",
        duration: int = 60,
        target_audience: str = "general"
    ) -> str:
        """
        Generate a detailed video prompt for LTX-Video

        Args:
            topic: Main topic/theme
            style: Visual style (cinematic, animated, documentary, etc.)
            duration: Video duration in seconds
            target_audience: Target audience

        Returns:
            str: Detailed video prompt
        """
        if self.api_key:
            return self._generate_with_gpt(topic, style, duration, target_audience)
        else:
            return self._generate_basic_prompt(topic, style, duration)

    def _generate_with_gpt(
        self,
        topic: str,
        style: str,
        duration: int,
        target_audience: str
    ) -> str:
        """Generate prompt using GPT-4"""
        try:
            logger.info(f"Generating video prompt with GPT for topic: {topic}")

            prompt = f"""Generate a detailed, cinematic video prompt for an AI video generator (LTX-Video).

Topic: {topic}
Style: {style}
Duration: {duration} seconds
Target Audience: {target_audience}

Create a vivid, detailed prompt that:
1. Describes the visual composition and cinematography
2. Includes specific camera movements and angles
3. Specifies color palette and lighting
4. Mentions mood and atmosphere
5. Is exactly suitable for a {duration}s short-form video

Return only the video prompt, no additional text."""

            response = openai.ChatCompletion.create(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert at creating detailed prompts for AI video generators."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=500
            )

            video_prompt = response.choices[0].message.content.strip()
            logger.info("Video prompt generated successfully")
            return video_prompt

        except Exception as e:
            logger.error(f"Error generating prompt with GPT: {str(e)}")
            return self._generate_basic_prompt(topic, style, duration)

    def _generate_basic_prompt(self, topic: str, style: str, duration: int) -> str:
        """Generate basic prompt without GPT"""
        template = f"""A {style} video about {topic}.
The video is {duration} seconds long.
High-quality cinematography with dynamic camera movements.
Professional color grading and lighting.
Modern, engaging visual effects.
Suitable for social media sharing."""
        return template

    def generate_audio_script(
        self,
        topic: str,
        duration: int = 60,
        tone: str = "professional"
    ) -> str:
        """
        Generate audio script for voice-over

        Args:
            topic: Main topic
            duration: Expected duration in seconds
            tone: Voice tone (professional, casual, exciting, etc.)

        Returns:
            str: Audio script
        """
        if self.api_key:
            return self._generate_script_with_gpt(topic, duration, tone)
        else:
            return self._generate_basic_script(topic, tone)

    def _generate_script_with_gpt(self, topic: str, duration: int, tone: str) -> str:
        """Generate script using GPT-4"""
        try:
            logger.info(f"Generating audio script with GPT for topic: {topic}")

            prompt = f"""Generate a compelling audio script (voice-over) for a short-form video.

Topic: {topic}
Expected Duration: {duration} seconds (roughly {int(duration * 2.5)} words)
Tone: {tone}

Create a script that:
1. Starts with an attention-grabbing hook
2. Provides valuable information or entertainment
3. Maintains the specified tone throughout
4. Ends with a call-to-action or memorable conclusion
5. Is natural and conversational

Return only the script text, no formatting or stage directions."""

            response = openai.ChatCompletion.create(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert copywriter creating engaging scripts for short-form videos."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=300
            )

            script = response.choices[0].message.content.strip()
            logger.info("Audio script generated successfully")
            return script

        except Exception as e:
            logger.error(f"Error generating script with GPT: {str(e)}")
            return self._generate_basic_script(topic, tone)

    def _generate_basic_script(self, topic: str, tone: str) -> str:
        """Generate basic script without GPT"""
        templates = {
            "professional": f"Today we're exploring {topic}. This is an important subject that affects many people. Let's dive into the details and understand what makes this topic so significant.",
            "casual": f"Hey! So we're talking about {topic} today. This is pretty cool stuff, and I think you'll find it interesting. Let me break it down for you.",
            "exciting": f"Wow! Get ready to discover {topic}! This is absolutely mind-blowing. You won't believe what we're about to show you!"
        }
        return templates.get(tone, templates["professional"])

    def enhance_script(self, script: str) -> str:
        """Enhance existing script with GPT"""
        try:
            if not self.api_key:
                logger.warning("Cannot enhance script without OpenAI API key")
                return script

            logger.info("Enhancing script with GPT")

            response = openai.ChatCompletion.create(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert at refining and improving scripts for maximum impact."
                    },
                    {
                        "role": "user",
                        "content": f"Please enhance this script for better engagement and clarity:\n\n{script}"
                    }
                ],
                temperature=0.7,
                max_tokens=400
            )

            enhanced = response.choices[0].message.content.strip()
            logger.info("Script enhancement completed")
            return enhanced

        except Exception as e:
            logger.error(f"Error enhancing script: {str(e)}")
            return script
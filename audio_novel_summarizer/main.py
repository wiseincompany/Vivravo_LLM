"""
Audio Novel Voice-Preserving Summarization System

This system processes audio files through:
1. STT (Speech-to-Text): Transcribes audio to text using Whisper (HuggingFace)
2. LLM (Summarization): Summarizes the transcribed text using gogamza/kobart-base-v2 (HuggingFace)
3. TTS (Text-to-Speech): Generates audio with voice cloning using XTTS-v2

Memory-optimized sequential processing to work on GPUs with 12-16GB VRAM.
"""

import os
import gc
import sys
import re
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from dotenv import load_dotenv

import torch
import numpy as np
import soundfile as sf

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./outputs"))
TEMP_DIR = Path(os.getenv("TEMP_DIR", "./temp"))
STT_MODEL = os.getenv("STT_MODEL", "openai/whisper-large-v3")
LLM_MODEL = os.getenv("LLM_MODEL", "gogamza/kobart-base-v2")  # HuggingFace 요약 모델
TTS_MODEL = os.getenv("TTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")

# Create directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)


def clear_memory():
    """Clear GPU and CPU memory"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    logger.info("Memory cleared")


def load_audio(audio_path: str) -> tuple:
    """
    Load audio file and return audio array and sample rate
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        tuple: (audio_array, sample_rate)
    """
    logger.info(f"Loading audio file: {audio_path}")
    audio, sr = sf.read(audio_path)
    logger.info(f"Audio loaded: shape={audio.shape}, sample_rate={sr}Hz, duration={len(audio)/sr:.2f}s")
    return audio, sr


def stt_whisper(audio_path: str, model_name: str = STT_MODEL) -> str:
    """
    Speech-to-Text using Whisper (Hugging Face transformers)
    
    Args:
        audio_path: Path to audio file
        model_name: Whisper model name
        
    Returns:
        str: Transcribed text
    """
    logger.info("=" * 70)
    logger.info("STEP 1: Speech-to-Text (STT) using Whisper")
    logger.info("=" * 70)
    
    try:
        from transformers import pipeline
        
        logger.info(f"Loading Whisper model: {model_name}")
        logger.info(f"Device: {DEVICE}")
        
        # Create Whisper pipeline
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=0 if DEVICE == "cuda" and torch.cuda.is_available() else -1,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        )
        
        logger.info("Transcribing audio...")
        result = pipe(audio_path, return_timestamps=False)
        transcribed_text = result["text"]
        
        logger.info(f"Transcription completed. Length: {len(transcribed_text)} characters")
        logger.info(f"Transcribed text preview: {transcribed_text[:200]}...")
        
        # Clean up
        del pipe
        clear_memory()
        
        return transcribed_text
        
    except Exception as e:
        logger.error(f"STT error: {str(e)}")
        raise


def summarize_text(text: str, model_name: str = LLM_MODEL) -> str:
    """
    Summarize text using HuggingFace model (gogamza/kobart-base-v2)
    
    Args:
        text: Text to summarize
        model_name: HuggingFace model name (default: gogamza/kobart-base-v2)
        
    Returns:
        str: Summarized text
    """
    logger.info("=" * 70)
    logger.info("STEP 2: Text Summarization using HuggingFace LLM")
    logger.info("=" * 70)
    
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        
        logger.info(f"Loading HuggingFace summarization model: {model_name}")
        logger.info(f"Device: {DEVICE}")
        
        # Load tokenizer and model
        token_kwargs = {}
        if HUGGINGFACE_API_TOKEN:
            token_kwargs["token"] = HUGGINGFACE_API_TOKEN
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, **token_kwargs)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            **token_kwargs
        ).to(DEVICE)
        
        logger.info(f"Summarizing text (length: {len(text)} characters)")
        
        # Tokenize input
        inputs = tokenizer(
            text,
            max_length=512,  # 모델의 최대 입력 길이
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).to(DEVICE)
        
        # Generate summary
        with torch.no_grad():
            # 긴 텍스트는 더 짧게 요약
            max_length = 150 if len(text) > 5000 else 200
            min_length = 80 if len(text) > 5000 else 100
            
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=max_length,
                min_length=min_length,
                num_beams=8,
                length_penalty=1.2,
                early_stopping=True,
                no_repeat_ngram_size=5,
                repetition_penalty=2.0
            )
        
        # Decode summary
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        
        # 반복 제거 (간단한 후처리)
        # 연속된 동일 단어 제거
        words = summary.split()
        cleaned_words = []
        prev_word = None
        for word in words:
            if word != prev_word:
                cleaned_words.append(word)
            prev_word = word
        summary = ' '.join(cleaned_words)
        
        logger.info(f"Summarization completed. Summary length: {len(summary)} characters")
        logger.info(f"Summary preview: {summary[:200]}...")
        
        # Clean up
        del model, tokenizer
        clear_memory()
        
        return summary
        
    except Exception as e:
        logger.error(f"Summarization error: {str(e)}")
        raise


def tts_xtts_v2(
    text: str,
    speaker_wav: str,
    output_path: str,
    model_name: str = TTS_MODEL
) -> str:
    """
    Text-to-Speech with Voice Cloning using XTTS-v2
    
    Args:
        text: Text to synthesize
        speaker_wav: Path to reference audio for voice cloning
        output_path: Path to save output audio
        model_name: XTTS model name
        
    Returns:
        str: Path to generated audio file
    """
    logger.info("=" * 70)
    logger.info("STEP 3: Text-to-Speech (TTS) with Voice Cloning using XTTS-v2")
    logger.info("=" * 70)
    
    try:
        from TTS.api import TTS
        
        logger.info(f"Loading XTTS-v2 model: {model_name}")
        logger.info(f"Device: {DEVICE}")
        logger.info(f"Reference speaker audio: {speaker_wav}")
        
        # Initialize TTS
        tts = TTS(
            model_name=model_name,
            progress_bar=True,
            gpu=DEVICE == "cuda"
        )
        
        logger.info("Generating speech with voice cloning...")
        
        # Generate speech with voice cloning
        tts.tts_to_file(
            text=text,
            speaker_wav=speaker_wav,
            language="ko",  # 한국어 (다국어 지원: "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko")
            file_path=output_path
        )
        
        logger.info(f"TTS completed. Output saved to: {output_path}")
        
        # Get audio info
        audio, sr = sf.read(output_path)
        duration = len(audio) / sr
        logger.info(f"Generated audio: duration={duration:.2f}s, sample_rate={sr}Hz")
        
        # Clean up
        del tts
        clear_memory()
        
        return output_path
        
    except Exception as e:
        logger.error(f"TTS error: {str(e)}")
        raise


def process_audio_novel(
    input_audio: str,
    output_audio: Optional[str] = None,
    language: str = "ko"
) -> Dict[str, Any]:
    """
    Complete pipeline: STT -> Summarization -> TTS with Voice Cloning
    
    Args:
        input_audio: Path to input audio file
        output_audio: Path to output audio file (if None, auto-generated)
        language: Language code for TTS ("ko", "en", etc.)
        
    Returns:
        dict: Processing results with paths and metadata
    """
    logger.info("=" * 70)
    logger.info("Audio Novel Voice-Preserving Summarization System")
    logger.info("=" * 70)
    logger.info(f"Input audio: {input_audio}")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Language: {language}")
    logger.info("")
    
    # Validate input
    input_path = Path(input_audio)
    if not input_path.exists():
        raise FileNotFoundError(f"Input audio file not found: {input_audio}")
    
    # Generate output path if not provided
    if output_audio is None:
        output_audio = str(OUTPUT_DIR / f"{input_path.stem}_summary.wav")
    
    output_path = Path(output_audio)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    results = {
        "input_audio": str(input_path),
        "output_audio": str(output_path),
        "transcribed_text": None,
        "summary_text": None,
        "language": language
    }
    
    try:
        # Step 1: STT
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 1: Speech-to-Text")
        logger.info("=" * 70)
        transcribed_text = stt_whisper(str(input_path))
        results["transcribed_text"] = transcribed_text
        
        # Save transcribed text
        transcript_path = OUTPUT_DIR / f"{input_path.stem}_transcript.txt"
        transcript_path.write_text(transcribed_text, encoding="utf-8")
        logger.info(f"Transcript saved to: {transcript_path}")
        
        # Step 2: Summarization
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 2: Text Summarization")
        logger.info("=" * 70)
        summary_text = summarize_text(transcribed_text)
        results["summary_text"] = summary_text
        
        # Save summary
        summary_path = OUTPUT_DIR / f"{input_path.stem}_summary.txt"
        summary_path.write_text(summary_text, encoding="utf-8")
        logger.info(f"Summary saved to: {summary_path}")
        
        # Step 3: TTS with Voice Cloning
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 3: Text-to-Speech with Voice Cloning")
        logger.info("=" * 70)
        tts_output = tts_xtts_v2(
            text=summary_text,
            speaker_wav=str(input_path),
            output_path=str(output_path),
            model_name=TTS_MODEL
        )
        results["output_audio"] = tts_output
        
        # Final summary
        logger.info("\n" + "=" * 70)
        logger.info("✅ Processing Complete!")
        logger.info("=" * 70)
        logger.info(f"Input audio: {input_path}")
        logger.info(f"Output audio: {output_path}")
        logger.info(f"Transcript: {transcript_path}")
        logger.info(f"Summary: {summary_path}")
        logger.info("")
        
        # Get final audio info
        audio, sr = sf.read(str(output_path))
        duration = len(audio) / sr
        logger.info(f"Final audio duration: {duration:.2f} seconds")
        logger.info(f"Compression ratio: {duration / (len(transcribed_text) / 150 * 60):.2%}")  # Rough estimate
        
        return results
        
    except Exception as e:
        logger.error(f"Pipeline error: {str(e)}")
        raise


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Audio Novel Voice-Preserving Summarization System"
    )
    parser.add_argument(
        "input_audio",
        type=str,
        help="Path to input audio file (.wav, .mp3, etc.)"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Path to output audio file (default: auto-generated)"
    )
    parser.add_argument(
        "-l", "--language",
        type=str,
        default="ko",
        choices=["ko", "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu"],
        help="Language code for TTS (default: ko)"
    )
    
    args = parser.parse_args()
    
    try:
        results = process_audio_novel(
            input_audio=args.input_audio,
            output_audio=args.output,
            language=args.language
        )
        
        print("\n" + "=" * 70)
        print("✅ Success!")
        print("=" * 70)
        print(f"Output audio: {results['output_audio']}")
        print("=" * 70)
        
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()


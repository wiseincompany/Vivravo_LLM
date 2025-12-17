import torch
import torchaudio
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech
from transformers import SpeechT5HifiGan
from datasets import load_dataset
import numpy as np
from pathlib import Path
from config import (
    HUGGINGFACE_API_TOKEN,
    HUGGINGFACE_TTS_MODEL,
    DEVICE,
    TTS_SAMPLE_RATE,
    OUTPUT_DIR
)
from utils.logger import logger

# MeloTTS-Korean 지원 (선택사항)
try:
    from melo.api import TTS as MeloTTS
    HAS_MELO = True
except ImportError:
    MeloTTS = None  # type: ignore
    HAS_MELO = False

class TTSEngine:
    """Text-to-Speech Engine using HuggingFace SpeechT5 or MeloTTS-Korean"""

    def __init__(self, use_melo: bool = True):
        """
        Initialize TTS models and components
        
        Args:
            use_melo: If True and MeloTTS is available, use MeloTTS-Korean. Otherwise use SpeechT5.
        """
        # CUDA 사용 가능 여부 확인 후 디바이스 설정
        if DEVICE == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available. Falling back to CPU.")
            self.device = "cpu"
        else:
            self.device = DEVICE
        
        self.sample_rate = TTS_SAMPLE_RATE
        self.use_melo = use_melo and HAS_MELO
        self.melo_model = None

        # MeloTTS-Korean 우선 사용 (한국어 지원)
        if self.use_melo:
            try:
                logger.info(f"Initializing MeloTTS-Korean on {self.device}...")
                self.melo_model = MeloTTS(language='KR', device=self.device)
                logger.info("MeloTTS-Korean initialized successfully")
                return  # MeloTTS 초기화 성공 시 SpeechT5 초기화 건너뛰기
            except Exception as e:
                logger.warning(f"Failed to initialize MeloTTS: {str(e)}. Falling back to SpeechT5.")
                self.use_melo = False

        # SpeechT5 초기화 (MeloTTS가 없거나 실패한 경우)
        try:
            logger.info(f"Loading SpeechT5 processor and model on {self.device}...")
            self.processor = SpeechT5Processor.from_pretrained(
                "microsoft/speecht5_tts",
                token=HUGGINGFACE_API_TOKEN
            )

            self.model = SpeechT5ForTextToSpeech.from_pretrained(
                "microsoft/speecht5_tts",
                token=HUGGINGFACE_API_TOKEN
            ).to(self.device)

            logger.info("Loading vocoder...")
            self.vocoder = SpeechT5HifiGan.from_pretrained(
                "microsoft/speecht5_hifigan",
                token=HUGGINGFACE_API_TOKEN
            ).to(self.device)

            # Load speaker embeddings
            # 최신 datasets 라이브러리에서 cmu-arctic-xvectors가 지원되지 않으므로
            # 대신 직접 embeddings를 생성하거나 기본값 사용
            logger.info("Loading speaker embeddings...")
            try:
                # 방법 1: 직접 데이터셋에서 로드 시도 (구버전 호환)
                try:
                    embeddings_dataset = load_dataset(
                        "Matthijs/cmu-arctic-xvectors",
                        split="validation",
                        token=HUGGINGFACE_API_TOKEN,
                        trust_remote_code=True
                    )
                    self.speaker_embeddings = torch.tensor(
                        embeddings_dataset[7306]["xvector"]
                    ).unsqueeze(0).to(self.device)
                    logger.info("Speaker embeddings loaded from dataset")
                except Exception as e:
                    logger.warning(f"Could not load embeddings from dataset: {str(e)}")
                    # 방법 2: 기본 speaker embeddings 생성 (랜덤 또는 평균값)
                    # SpeechT5는 512차원의 speaker embeddings를 사용
                    logger.info("Using default speaker embeddings")
                    self.speaker_embeddings = torch.zeros(1, 512).to(self.device)
            except Exception as e:
                logger.warning(f"Error loading speaker embeddings: {str(e)}")
                # 기본값 사용
                self.speaker_embeddings = torch.zeros(1, 512).to(self.device)

            logger.info("TTS Engine initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize TTS Engine: {str(e)}")
            raise

    def synthesize(self, text: str, output_path: str = None, speaker_id: int = None, speed: float = 1.0) -> tuple:
        """
        Synthesize speech from text

        Args:
            text: Input text to synthesize
            output_path: Path to save output audio file
            speaker_id: MeloTTS speaker ID (only used with MeloTTS)
            speed: Speech speed (only used with MeloTTS, 1.0 is normal)

        Returns:
            tuple: (audio_array, sample_rate, output_path)
        """
        try:
            logger.info(f"Synthesizing audio for text: {text[:50]}...")

            # MeloTTS 사용
            if self.use_melo and self.melo_model is not None:
                # 임시 파일 경로 생성
                if output_path is None:
                    output_path = Path(OUTPUT_DIR) / "audio" / f"tts_output.wav"
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                else:
                    output_path = Path(output_path)
                    output_path.parent.mkdir(parents=True, exist_ok=True)

                # 스피커 ID 확인
                if speaker_id is None:
                    speaker_ids = self.melo_model.hps.data.spk2id
                    if 'KR' in speaker_ids:
                        speaker_id = speaker_ids['KR']
                    else:
                        # KR이 없으면 첫 번째 스피커 사용
                        speaker_id = list(speaker_ids.values())[0] if speaker_ids else 0

                # MeloTTS로 음성 생성
                self.melo_model.tts_to_file(text, speaker_id, str(output_path), speed=speed)
                
                # 오디오 파일 읽기
                import soundfile as sf
                audio_array, sample_rate = sf.read(str(output_path))
                self.sample_rate = sample_rate
                
                logger.info(f"Audio generated using MeloTTS-Korean: {output_path}")
                return audio_array, self.sample_rate, str(output_path)

            # SpeechT5 사용 (기존 방식)
            # Process input text
            inputs = self.processor(text=text, return_tensors="pt").to(self.device)

            # Generate speech
            with torch.no_grad():
                speech = self.model.generate_speech(
                    inputs["input_ids"],
                    self.speaker_embeddings,
                    vocoder=self.vocoder
                )

            # Convert to numpy
            audio_array = speech.cpu().numpy()

            # Save to file if output_path provided
            if output_path is None:
                output_path = Path(OUTPUT_DIR) / "audio" / f"tts_output.wav"
                output_path.parent.mkdir(parents=True, exist_ok=True)

            # Save audio file
            # torchaudio.save가 torchcodec를 요구할 수 있으므로 soundfile 사용
            try:
                import soundfile as sf
                # audio_array는 1D 배열이어야 함
                if len(audio_array.shape) > 1:
                    audio_array = audio_array.squeeze()
                sf.write(str(output_path), audio_array, self.sample_rate)
                logger.info(f"Audio saved using soundfile: {output_path}")
            except ImportError:
                # soundfile이 없으면 torchaudio 사용 (fallback)
                try:
                    torchaudio.save(
                        str(output_path),
                        torch.from_numpy(audio_array).unsqueeze(0),
                        self.sample_rate
                    )
                except Exception as e:
                    # torchaudio도 실패하면 scipy 사용
                    try:
                        from scipy.io import wavfile
                        if len(audio_array.shape) > 1:
                            audio_array = audio_array.squeeze()
                        wavfile.write(str(output_path), self.sample_rate, audio_array)
                    except Exception as e2:
                        logger.error(f"Failed to save audio with all methods: {str(e2)}")
                        raise

            logger.info(f"Audio saved to: {output_path}")
            return audio_array, self.sample_rate, str(output_path)

        except Exception as e:
            logger.error(f"Error synthesizing audio: {str(e)}")
            raise

    def synthesize_batch(self, texts: list, output_dir: str = None) -> list:
        """
        Synthesize multiple texts

        Args:
            texts: List of text strings
            output_dir: Directory to save output files

        Returns:
            list: List of output file paths
        """
        output_paths = []

        try:
            for idx, text in enumerate(texts):
                if output_dir:
                    output_path = Path(output_dir) / f"audio_{idx}.wav"
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                else:
                    output_path = None

                _, _, file_path = self.synthesize(text, str(output_path) if output_path else None)
                output_paths.append(file_path)

            logger.info(f"Batch synthesis completed. Generated {len(output_paths)} audio files")
            return output_paths

        except Exception as e:
            logger.error(f"Error in batch synthesis: {str(e)}")
            raise

    def get_audio_duration(self, audio_path: str) -> float:
        """Get duration of audio file in seconds"""
        try:
            # soundfile 사용 (torchaudio의 torchcodec 의존성 문제 회피)
            import soundfile as sf
            info = sf.info(audio_path)
            duration = info.frames / info.samplerate
            return duration
        except ImportError:
            # soundfile이 없으면 torchaudio 사용 (fallback)
            try:
                waveform, sr = torchaudio.load(audio_path)
                duration = waveform.shape[1] / sr
                return duration
            except Exception as e:
                logger.error(f"Error getting audio duration: {str(e)}")
                raise
        except Exception as e:
            logger.error(f"Error getting audio duration: {str(e)}")
            raise

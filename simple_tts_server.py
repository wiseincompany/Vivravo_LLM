"""
간단한 HuggingFace TTS 서버
포트: 4040
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import os
from pathlib import Path
import torch
import torchaudio
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
from datasets import load_dataset
from dotenv import load_dotenv

# 환경 변수 로드
load_dotenv()

# 설정
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 4040))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./outputs"))
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")

# 출력 디렉토리 생성
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# FastAPI 앱 생성
app = FastAPI(
    title="HuggingFace TTS Server",
    description="음성 합성 API",
    version="1.0.0"
)

# CORS 활성화
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 템플릿 디렉토리
TEMPLATE_DIR = Path(__file__).parent / "templates"

# 전역 변수로 모델 로드
processor = None
model = None
vocoder = None
speaker_embeddings = None

def init_models():
    """모델 초기화"""
    global processor, model, vocoder, speaker_embeddings

    print("🔄 TTS 모델 로딩 중...")

    try:
        # 프로세서 로드
        processor = SpeechT5Processor.from_pretrained(
            "microsoft/speecht5_tts",
            token=HUGGINGFACE_TOKEN
        )
        print("✓ Processor 로드 완료")

        # 모델 로드
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"📱 Device: {device}")

        model = SpeechT5ForTextToSpeech.from_pretrained(
            "microsoft/speecht5_tts",
            token=HUGGINGFACE_TOKEN
        ).to(device)
        print("✓ Model 로드 완료")

        # 보코더 로드
        vocoder = SpeechT5HifiGan.from_pretrained(
            "microsoft/speecht5_hifigan",
            token=HUGGINGFACE_TOKEN
        ).to(device)
        print("✓ Vocoder 로드 완료")

        # 스피커 임베딩 로드 (더 안정적인 방법)
        try:
            embeddings_dataset = load_dataset(
                "Matthijs/cmu-arctic-xvectors",
                split="validation",
                trust_remote_code=True,
                token=HUGGINGFACE_TOKEN
            )
            speaker_embeddings = torch.tensor(
                embeddings_dataset[7306]["xvector"]
            ).unsqueeze(0).to(device)
        except Exception as e:
            print(f"⚠️  임베딩 로드 실패, 임의의 임베딩 사용: {str(e)}")
            # 임의의 스피커 임베딩 생성 (고정된 차원: 512)
            speaker_embeddings = torch.randn(1, 512).to(device)
        print("✓ Speaker embeddings 로드 완료")

        print("✅ 모든 모델 로드 완료!")
        return True

    except Exception as e:
        print(f"❌ 모델 로드 실패: {str(e)}")
        return False

# 모델 초기화
models_loaded = init_models()

# Pydantic 모델
class TTSRequest(BaseModel):
    text: str
    output_format: Optional[str] = "wav"  # wav, mp3

class TTSResponse(BaseModel):
    status: str
    message: str
    audio_file: Optional[str] = None
    duration: Optional[float] = None

# 엔드포인트
@app.get("/", response_class=HTMLResponse)
async def root():
    """루트 엔드포인트 - HTML UI 제공"""
    html_file = TEMPLATE_DIR / "index.html"
    if html_file.exists():
        with open(html_file, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        return """
        <html>
            <body style="font-family: Arial; padding: 20px;">
                <h1>🎤 HuggingFace TTS Server</h1>
                <p>서버가 실행 중입니다!</p>
                <p>API 문서: <a href="/docs">/docs</a></p>
                <p>상태: ✅ 정상 작동</p>
            </body>
        </html>
        """

@app.get("/health")
async def health():
    """헬스 체크"""
    return {
        "status": "healthy" if models_loaded else "degraded",
        "service": "HuggingFace TTS",
        "models_ready": models_loaded
    }

@app.post("/tts", response_model=TTSResponse)
async def synthesize(request: TTSRequest):
    """
    텍스트를 음성으로 변환

    Args:
        text: 합성할 텍스트

    Returns:
        음성 파일 정보
    """

    if not models_loaded:
        raise HTTPException(
            status_code=503,
            detail="TTS 모델이 아직 로드되지 않았습니다"
        )

    try:
        if not request.text or len(request.text.strip()) == 0:
            raise HTTPException(status_code=400, detail="텍스트를 입력해주세요")

        print(f"🎤 합성 중: {request.text[:50]}...")

        # 텍스트 처리
        inputs = processor(
            text=request.text,
            return_tensors="pt"
        ).to(model.device)

        # 음성 생성
        with torch.no_grad():
            speech = model.generate_speech(
                inputs["input_ids"],
                speaker_embeddings,
                vocoder=vocoder
            )

        # 샘플레이트
        sample_rate = 16000

        # 파일 저장
        output_file = OUTPUT_DIR / "tts_output.wav"
        torchaudio.save(
            str(output_file),
            speech.cpu().unsqueeze(0),
            sample_rate
        )

        # 길이 계산
        duration = speech.shape[0] / sample_rate

        print(f"✅ 완료: {output_file} ({duration:.2f}초)")

        return TTSResponse(
            status="success",
            message="음성 합성 완료",
            audio_file=str(output_file),
            duration=duration
        )

    except Exception as e:
        print(f"❌ 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download/{filename}")
async def download_audio(filename: str):
    """합성된 음성 다운로드"""
    file_path = OUTPUT_DIR / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다")

    return FileResponse(
        path=file_path,
        media_type="audio/wav",
        filename=filename
    )

@app.post("/batch-tts")
async def batch_synthesize(texts: list[str]):
    """
    여러 텍스트를 한번에 합성

    Args:
        texts: 합성할 텍스트 목록

    Returns:
        합성 결과 목록
    """

    if not models_loaded:
        raise HTTPException(status_code=503, detail="모델이 로드되지 않았습니다")

    results = []

    try:
        for i, text in enumerate(texts):
            print(f"[{i+1}/{len(texts)}] 처리 중...")

            inputs = processor(text=text, return_tensors="pt").to(model.device)

            with torch.no_grad():
                speech = model.generate_speech(
                    inputs["input_ids"],
                    speaker_embeddings,
                    vocoder=vocoder
                )

            sample_rate = 16000
            output_file = OUTPUT_DIR / f"tts_batch_{i}.wav"
            torchaudio.save(
                str(output_file),
                speech.cpu().unsqueeze(0),
                sample_rate
            )

            duration = speech.shape[0] / sample_rate

            results.append({
                "text": text,
                "file": str(output_file),
                "duration": duration,
                "status": "success"
            })

        return {
            "status": "success",
            "total": len(results),
            "results": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 시작
if __name__ == "__main__":
    import uvicorn

    print("="*60)
    print("🚀 HuggingFace TTS 서버 시작")
    print(f"   주소: http://{HOST}:{PORT}")
    print(f"   모델 상태: {'✅ 준비됨' if models_loaded else '⚠️ 로딩 중'}")
    print("="*60)

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info"
    )

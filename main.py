from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import Optional
import os
from pathlib import Path

from config import HOST, PORT, DEBUG
from utils.logger import logger
# VideoGenerator와 TextSummarizer는 지연 로딩을 위해 여기서 import하지 않음 (numpy/tensorflow 의존성 문제 방지)
# from src.text_summarizer import TextSummarizer

# Initialize FastAPI app
app = FastAPI(
    title="Vivravo Lightricks Video Generator",
    description="AI-powered short-form video generation with audio synthesis",
    version="1.0.0"
)

# Initialize VideoGenerator (지연 로딩 - tensorflow 의존성 문제 방지)
video_generator = None
def get_video_generator():
    """VideoGenerator를 지연 로딩하는 함수"""
    global video_generator
    if video_generator is None:
        try:
            from src import VideoGenerator
            video_generator = VideoGenerator()
            logger.info("✓ VideoGenerator initialized successfully")
        except Exception as e:
            logger.warning(f"⚠️  VideoGenerator initialization warning: {str(e)}")
            logger.info("Video generation features may be limited until models load")
    return video_generator

# Initialize TextSummarizer (지연 로딩 - numpy 의존성 문제 방지)
text_summarizer = None
def get_text_summarizer():
    """TextSummarizer를 지연 로딩하는 함수"""
    global text_summarizer
    if text_summarizer is None:
        try:
            from src.text_summarizer import TextSummarizer
            text_summarizer = TextSummarizer()
            logger.info("✓ TextSummarizer initialized successfully")
        except Exception as e:
            logger.warning(f"⚠️  TextSummarizer initialization warning: {str(e)}")
            logger.info("Summarization features may be limited")
    return text_summarizer

# Initialize TTSEngine (지연 로딩 - 실제 사용 시점에 초기화)
# TTSEngine은 import 시 tensorflow 의존성 문제가 있을 수 있으므로 지연 로딩 사용
tts_engine = None
def get_tts_engine():
    """TTSEngine을 지연 로딩하는 함수"""
    global tts_engine
    if tts_engine is None:
        try:
            from src.tts_engine import TTSEngine
            logger.info("Attempting to initialize TTSEngine...")
            tts_engine = TTSEngine()
            logger.info("✓ TTSEngine initialized successfully")
        except ImportError as e:
            logger.error(f"✗ TTSEngine import error: {str(e)}")
            logger.error("TTS features will not be available")
            # None을 반환하되, 호출자가 이를 확인할 수 있도록 함
            return None
        except Exception as e:
            logger.error(f"✗ TTSEngine initialization error: {str(e)}")
            logger.error("TTS features will not be available")
            import traceback
            logger.error(traceback.format_exc())
            # None을 반환하되, 호출자가 이를 확인할 수 있도록 함
            return None
    return tts_engine

# Pydantic models
class VideoGenerationRequest(BaseModel):
    topic: str
    video_style: Optional[str] = "cinematic"
    audio_tone: Optional[str] = "professional"
    duration: Optional[int] = 60
    wait_for_completion: Optional[bool] = False

class AudioGenerationRequest(BaseModel):
    script: str
    output_file: Optional[str] = None

class VideoStatusRequest(BaseModel):
    task_id: str

class VideoDownloadRequest(BaseModel):
    task_id: str
    output_path: Optional[str] = None

class SummarizeRequest(BaseModel):
    text: str
    max_length: Optional[int] = None
    min_length: Optional[int] = None
    style: Optional[str] = "concise"  # concise, detailed, bullet
    for_tts: Optional[bool] = False  # TTS용 요약 여부
    target_duration: Optional[int] = 60  # TTS 목표 재생 시간 (초, 기본값: 60초 = 1분)

class BatchSummarizeRequest(BaseModel):
    texts: list[str]
    max_length: Optional[int] = None

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Vivravo Lightricks Video Generator",
        "version": "1.0.0"
    }

# Video generation endpoints
@app.post("/api/v1/generate-complete")
async def generate_complete_video(request: VideoGenerationRequest):
    """
    Generate complete short-form video with audio

    Args:
        topic: Video topic
        video_style: Visual style
        audio_tone: Voice tone
        duration: Video duration in seconds
        wait_for_completion: Wait for video to complete

    Returns:
        Generated video and audio information
    """
    vg = get_video_generator()
    if not vg:
        raise HTTPException(status_code=503, detail="VideoGenerator not initialized")

    try:
        logger.info(f"Generating complete video for topic: {request.topic}")

        result = vg.generate_complete_video(
            topic=request.topic,
            video_style=request.video_style,
            audio_tone=request.audio_tone,
            duration=request.duration,
            wait_for_completion=request.wait_for_completion
        )

        if result["status"] == "failed":
            raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))

        return JSONResponse(content=result, status_code=200)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating complete video: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/generate-video-only")
async def generate_video_only(request: VideoGenerationRequest):
    """Generate video only (without audio)"""
    vg = get_video_generator()
    if not vg:
        raise HTTPException(status_code=503, detail="VideoGenerator not initialized")

    try:
        logger.info(f"Generating video only for topic: {request.topic}")

        result = vg.generate_video_only(
            topic=request.topic,
            video_style=request.video_style,
            duration=request.duration,
            wait_for_completion=request.wait_for_completion
        )

        if result["status"] == "failed":
            raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))

        return JSONResponse(content=result, status_code=200)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating video: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Audio generation endpoint
@app.post("/api/v1/generate-audio")
async def generate_audio(request: AudioGenerationRequest):
    """
    Generate audio from script using TTS

    Args:
        script: Text script to synthesize
        output_file: Optional output file path

    Returns:
        Generated audio file information
    """
    # VideoGenerator가 있으면 사용, 없으면 TTSEngine 직접 사용
    vg = get_video_generator()
    if vg:
        try:
            logger.info("Generating audio from script using VideoGenerator")
            result = vg.generate_audio_only(
                script=request.script,
                output_file=request.output_file
            )
            if result["status"] == "failed":
                raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
            return JSONResponse(content=result, status_code=200)
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error generating audio with VideoGenerator: {str(e)}")
            logger.info("Falling back to TTSEngine...")
            # VideoGenerator 실패 시 TTSEngine으로 폴백
            pass  # 아래 TTSEngine 코드로 계속 진행
    
    # TTSEngine 직접 사용 (VideoGenerator가 없거나 실패한 경우)
    tts = get_tts_engine()
    if not tts:
        logger.error("TTSEngine is not initialized")
        raise HTTPException(status_code=503, detail="TTS Engine not initialized. Please check server logs for initialization errors.")
    
    try:
        logger.info("Generating audio from script using TTSEngine directly")
        
        # 출력 파일 경로 설정
        output_path = request.output_file
        if not output_path:
            from pathlib import Path
            from config import OUTPUT_DIR
            import uuid
            output_path = str(Path(OUTPUT_DIR) / "audio" / f"tts_{uuid.uuid4().hex[:8]}.wav")
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # TTS 생성
        audio_array, sample_rate, saved_path = tts.synthesize(
            text=request.script,
            output_path=output_path
        )
        
        # 오디오 길이 계산
        duration = tts.get_audio_duration(saved_path)
        
        result = {
            "status": "success",
            "audio_file": saved_path,
            "audio_url": f"/audio/{Path(saved_path).name}",  # 서빙을 위한 URL
            "duration": duration,
            "sample_rate": sample_rate
        }
        
        return JSONResponse(content=result, status_code=200)
        
    except Exception as e:
        logger.error(f"Error generating audio with TTSEngine: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Video status endpoint
@app.post("/api/v1/video-status")
async def check_video_status(request: VideoStatusRequest):
    """
    Check status of a video generation task

    Args:
        task_id: Lightricks task ID

    Returns:
        Task status information
    """
    if not video_generator:
        raise HTTPException(status_code=503, detail="VideoGenerator not initialized")

    try:
        logger.info(f"Checking status for task: {request.task_id}")

        vg = get_video_generator()
        if not vg:
            raise HTTPException(status_code=503, detail="VideoGenerator not initialized")
        status = vg.check_video_status(request.task_id)

        if status.get("status") == "error":
            raise HTTPException(status_code=500, detail=status.get("error"))

        return JSONResponse(content=status, status_code=200)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error checking video status: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Video download endpoint
@app.post("/api/v1/download-video")
async def download_video(request: VideoDownloadRequest):
    """
    Download generated video

    Args:
        task_id: Lightricks task ID
        output_path: Optional output path

    Returns:
        File download or status
    """
    if not video_generator:
        raise HTTPException(status_code=503, detail="VideoGenerator not initialized")

    try:
        logger.info(f"Downloading video for task: {request.task_id}")

        vg = get_video_generator()
        if not vg:
            raise HTTPException(status_code=503, detail="VideoGenerator not initialized")
        video_path = vg.download_generated_video(
            request.task_id,
            request.output_path
        )

        if not os.path.exists(video_path):
            raise HTTPException(status_code=404, detail="Video file not found")

        return FileResponse(
            path=video_path,
            media_type="video/mp4",
            filename=Path(video_path).name
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading video: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Batch operations
@app.post("/api/v1/batch-generate")
async def batch_generate(topics: list[str]):
    """
    Generate videos for multiple topics (async)

    Args:
        topics: List of topics

    Returns:
        List of generation tasks
    """
    vg = get_video_generator()
    if not vg:
        raise HTTPException(status_code=503, detail="VideoGenerator not initialized")

    try:
        results = []
        for topic in topics:
            vg = get_video_generator()
            if not vg:
                raise HTTPException(status_code=503, detail="VideoGenerator not initialized")
            result = vg.generate_complete_video(
                topic=topic,
                wait_for_completion=False
            )
            results.append(result)

        return JSONResponse(content={"tasks": results}, status_code=200)

    except Exception as e:
        logger.error(f"Error in batch generation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Text summarization endpoints
@app.post("/api/v1/summarize")
async def summarize_text(request: SummarizeRequest):
    """
    텍스트를 요약합니다.

    Args:
        text: 요약할 텍스트
        max_length: 최대 요약 길이 (토큰 수, 선택사항)
        min_length: 최소 요약 길이 (토큰 수, 선택사항)
        style: 요약 스타일 (concise, detailed, bullet)
        for_tts: TTS용 요약 여부 (True면 target_duration에 맞춰 자동 조정)
        target_duration: TTS 목표 재생 시간 (초, 기본값: 60초 = 1분)

    Returns:
        요약 결과 및 통계 정보
    """
    ts = get_text_summarizer()
    if not ts:
        raise HTTPException(status_code=503, detail="TextSummarizer not initialized")

    try:
        logger.info(f"Summarizing text (length: {len(request.text)}, style: {request.style}, for_tts: {request.for_tts})")

        result = ts.summarize(
            text=request.text,
            max_length=request.max_length,
            min_length=request.min_length,
            style=request.style,
            for_tts=request.for_tts,
            target_duration=request.target_duration
        )

        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))

        return JSONResponse(content=result, status_code=200)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error summarizing text: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/batch-summarize")
async def batch_summarize(request: BatchSummarizeRequest):
    """
    여러 텍스트를 배치로 요약합니다.

    Args:
        texts: 요약할 텍스트 리스트
        max_length: 최대 요약 길이 (단어 수, 선택사항)

    Returns:
        요약 결과 리스트
    """
    if not text_summarizer:
        raise HTTPException(status_code=503, detail="TextSummarizer not initialized")

    try:
        logger.info(f"Batch summarizing {len(request.texts)} texts")

        ts = get_text_summarizer()
        if not ts:
            raise HTTPException(status_code=503, detail="TextSummarizer not initialized")
        results = ts.summarize_batch(
            texts=request.texts,
            max_length=request.max_length
        )

        return JSONResponse(content={"results": results}, status_code=200)

    except Exception as e:
        logger.error(f"Error in batch summarization: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Utility endpoint - Get API info
@app.get("/api/v1/info")
async def get_api_info():
    """Get API information and available endpoints"""
    return {
        "name": "Vivravo Lightricks Video Generator",
        "version": "1.0.0",
        "description": "AI-powered short-form video generation with audio synthesis",
        "endpoints": {
            "health": "GET /health",
            "generate_complete": "POST /api/v1/generate-complete",
            "generate_video": "POST /api/v1/generate-video-only",
            "generate_audio": "POST /api/v1/generate-audio",
            "check_status": "POST /api/v1/video-status",
            "download_video": "POST /api/v1/download-video",
            "batch_generate": "POST /api/v1/batch-generate",
            "summarize": "POST /api/v1/summarize",
            "batch_summarize": "POST /api/v1/batch-summarize",
            "info": "GET /api/v1/info"
        }
    }

# Error handling
@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    logger.error(f"ValueError: {str(exc)}")
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    import uvicorn

    logger.info(f"Starting Vivravo Lightricks API Server")
    logger.info(f"Server: {HOST}:{PORT}")
    logger.info(f"Debug: {DEBUG}")

    # reload=False로 설정 (import string이 필요하므로 비활성화)
    uvicorn.run(
        "main:app",  # import string 사용
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info"
    )
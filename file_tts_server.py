"""
의미 있는 웹툰 숏츠 생성을 위한 FastAPI 서버
- 웹툰 이미지 분석
- 의미 있는 대사/스토리 생성
- 대사와 가장 잘 맞는 이미지 선택
- 대사 기반 음성 합성 및 비디오 렌더링
"""

import os
import io
import re
import json
import math
import shutil
import logging
import textwrap
import subprocess
import wave
import random
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont, ImageStat
import imageio

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

try:
    from melo.api import TTS as MeloTTS
    HAS_MELO = True
except ImportError:
    MeloTTS = None  # type: ignore
    HAS_MELO = False

try:
    from pydub import AudioSegment
    HAS_PYDUB = True
except ImportError:
    HAS_PYDUB = False

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OpenAI = None  # type: ignore
    OPENAI_AVAILABLE = False

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    HF_TRANSFORMERS_AVAILABLE = True
except ImportError:
    pipeline = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    AutoModelForCausalLM = None  # type: ignore
    HF_TRANSFORMERS_AVAILABLE = False

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    easyocr = None  # type: ignore
    HAS_EASYOCR = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_CV2 = False


load_dotenv()

# 경로 설정
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = (BASE_DIR / "outputs").resolve()
UPLOAD_DIR = (OUTPUT_DIR / "uploads").resolve()
TEMPLATE_PATH = BASE_DIR / "templates" / "file_upload.html"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OCR_DEBUG_DIR = (OUTPUT_DIR / "ocr_debug").resolve()
OCR_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
ENABLE_OCR_DEBUG = os.getenv("OCR_DEBUG", "true").lower() == "true"
MAX_BUBBLE_PER_PANEL = int(os.getenv("MAX_BUBBLE_PER_PANEL", "6"))

# 환경 변수
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 4040))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

openai_client = OpenAI(api_key=OPENAI_API_KEY) if (OPENAI_AVAILABLE and OPENAI_API_KEY) else None
SAY_COMMAND = shutil.which("say")
TTS_AVAILABLE = HAS_MELO or HAS_GTTS or SAY_COMMAND is not None

# MeloTTS 모델 초기화 (전역 변수로 한 번만 로드)
melo_tts_model = None
if HAS_MELO:
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        melo_tts_model = MeloTTS(language='KR', device=device)
        logger.info(f"MeloTTS-Korean 모델 초기화 완료 (device: {device})")
    except Exception as e:
        logger.warning(f"MeloTTS 초기화 실패: {str(e)}")
        melo_tts_model = None
caption_pipeline = None
translation_pipeline = None
hf_text_tokenizer = None
hf_text_model = None
ocr_reader = None
OCR_DEBUG = os.getenv("OCR_DEBUG", "false").lower() == "true"

# FastAPI 설정
app = FastAPI(
    title="파일 처리 TTS + 비디오 생성",
    description="웹툰 이미지를 기반으로 의미 있는 숏츠 영상을 생성합니다.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = logging.getLogger("webtoon_shorts")
logger.setLevel(logging.INFO)


# ======================
# 유틸리티 함수
# ======================

def read_template() -> str:
    if not TEMPLATE_PATH.exists():
        return "<h1>템플릿을 찾을 수 없습니다.</h1>"
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def init_huggingface_pipelines():
    global caption_pipeline, translation_pipeline, hf_text_tokenizer, hf_text_model
    if not HF_TRANSFORMERS_AVAILABLE:
        return
    cache_dir = BASE_DIR / ".hf_cache"
    cache_dir.mkdir(exist_ok=True)
    if caption_pipeline is None:
        try:
            model_name = os.getenv("HF_CAPTION_MODEL", "Salesforce/blip-image-captioning-large")
            caption_pipeline = pipeline(
                "image-to-text",
                model=model_name,
                device="cpu",
                model_kwargs={"cache_dir": str(cache_dir)},
            )
        except Exception as exc:
            logger.warning("HuggingFace 이미지 캡션 로드 실패: %s", exc)
            caption_pipeline = None
    if translation_pipeline is None:
        try:
            translation_model = os.getenv("HF_TRANSLATION_MODEL", "Helsinki-NLP/opus-mt-en-ko")
            translation_pipeline = pipeline(
                "translation_en_to_ko",
                model=translation_model,
                device="cpu",
                model_kwargs={"cache_dir": str(cache_dir)},
            )
        except Exception as exc:
            logger.warning("HuggingFace 번역 모델 로드 실패: %s", exc)
            translation_pipeline = None
    if hf_text_model is None and AutoTokenizer and AutoModelForCausalLM:
        try:
            text_model = os.getenv("HF_TEXT_MODEL", "kakaobrain/kogpt2")
            hf_text_tokenizer = AutoTokenizer.from_pretrained(text_model)
            hf_text_model = AutoModelForCausalLM.from_pretrained(text_model)
        except Exception as exc:
            logger.warning("HuggingFace 텍스트 생성 모델 로드 실패: %s", exc)
            hf_text_tokenizer = None
            hf_text_model = None


def rgb_to_color_name(rgb: Tuple[float, float, float]) -> str:
    r, g, b = rgb
    colors = [
        ("붉은", (255, 70, 70)),
        ("주황빛", (255, 140, 0)),
        ("노란", (255, 215, 0)),
        ("초록빛", (60, 179, 113)),
        ("푸른", (70, 130, 180)),
        ("보랏빛", (138, 43, 226)),
        ("분홍빛", (255, 105, 180)),
        ("차분한 회색", (128, 128, 128)),
    ]
    best_name = "중간 톤"
    best_dist = 1e9
    for name, ref in colors:
        dist = math.sqrt((r - ref[0]) ** 2 + (g - ref[1]) ** 2 + (b - ref[2]) ** 2)
        if dist < best_dist:
            best_name = name
            best_dist = dist
    return best_name


def contains_korean(text: str) -> bool:
    return bool(re.search(r"[가-힣]", text or ""))


def translate_text_to_korean(text: str, fallback: str) -> str:
    clean_text = (text or "").strip()
    if not clean_text:
        return fallback

    if translation_pipeline:
        try:
            result = translation_pipeline(clean_text)
            translated = result[0]["translation_text"].strip()
            if translated:
                return translated
        except Exception as exc:
            logger.warning("번역 파이프라인 오류: %s", exc)

    if openai_client:
        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "너는 전문 번역가이다. 영어 문장을 자연스러운 한국어로 번역해줘."},
                    {"role": "user", "content": clean_text}
                ],
                max_tokens=200,
                temperature=0.2
            )
            translated = response.choices[0].message.content.strip()
            if translated:
                return translated
        except Exception as exc:
            logger.warning("OpenAI 번역 실패: %s", exc)

    if contains_korean(clean_text):
        return clean_text
    return fallback or clean_text


OCR_EFFECT_WORDS = {
    "팡",
    "펑",
    "팍",
    "꽝",
    "쾅",
    "쿵",
    "쿵쿵",
    "탕",
    "탕!",
    "우와",
    "꺄악",
    "하악",
    "하악!",
    "하앙",
    "하앙!",
    "하아",
    "하아!",
    "흐윽",
    "흐억",
    "으악",
    "윽",
    "윽!",
    "스윽",
    "스르륵",
    "후웃",
    "후욱",
    "아앗",
    "아앗!",
}

OCR_REPLACEMENTS = {
    "못 참켓": "못 참겠",
    "못참켓": "못 참겠",
    "못참겟": "못 참겠",
    "못참울": "못 참을",
    "못참울 은데": "못 참을 있는데",
    "못참울 은데": "못 참을 있는데",
    "니꺼": "네 거",
    "네꺼": "네 거",
    "니것": "네 것",
    "사왕": "사랑",
    "사왕?": "사랑?",
    "사왘": "사랑",
    "사윽": "사랑",
    "아이스크리": "아이스크림",
    "사용": "사랑",
    "4앙": "사랑",
    "뼈": "때",
    "1": "",
    "하아앙": "하앙",
}


def normalize_ocr_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = re.sub(r"[\"'`]", "", cleaned)
    cleaned = re.sub(r"[\[\]\(\){}]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"[0-9]{2,}", " ", cleaned)
    cleaned = re.sub(r"[A-Za-z]{2,}", " ", cleaned)
    cleaned = re.sub(r"(.)\\1{3,}", r"\\1\\1", cleaned)
    cleaned = re.sub(r"[!?]{3,}", "!!", cleaned)
    for src, dst in OCR_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)
    if cleaned in OCR_EFFECT_WORDS:
        return ""
    if cleaned.isdigit():
        return ""
    if len(cleaned) <= 1:
        return ""
    return cleaned


def crop_with_padding(img: Image.Image, bbox: Tuple[int, int, int, int], padding: int = 15) -> Image.Image:
    x, y, w, h = bbox
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(img.width, x + w + padding)
    bottom = min(img.height, y + h + padding)
    return img.crop((left, top, right, bottom))


def detect_speech_bubble_regions(img: Image.Image) -> List[Tuple[int, int, int, int]]:
    if not HAS_CV2:
        return []
    np_img = np.array(img.convert("RGB"))
    bgr = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        11,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    img_area = img.width * img.height
    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < img_area * 0.004 or area > img_area * 0.5:
            continue
        aspect = h / (w + 1e-6)
        if aspect < 0.3 or aspect > 5.0:
            continue
        boxes.append((x, y, w, h))

    boxes.sort(key=lambda item: item[1])
    if MAX_BUBBLE_PER_PANEL:
        return boxes[:MAX_BUBBLE_PER_PANEL]
    return boxes


def save_ocr_debug_image(img: Image.Image, prefix: str):
    if not OCR_DEBUG:
        return
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = OCR_DEBUG_DIR / f"{prefix}_{timestamp}.jpg"
    try:
        img.save(path, quality=90)
        logger.info("OCR 디버그 이미지 저장: %s", path)
    except Exception as exc:
        logger.warning("OCR 디버그 이미지 저장 실패(%s): %s", path, exc)


def preprocess_image_for_ocr(img: Image.Image) -> Image.Image:
    """OCR 정확도 향상을 위한 이미지 전처리 (강화 버전)"""
    img_array = np.array(img)
    
    # 그레이스케일 변환
    if len(img_array.shape) == 3:
        gray = np.dot(img_array[...,:3], [0.2989, 0.5870, 0.1140])
    else:
        gray = img_array
    
    # 노이즈 제거를 위한 가우시안 블러 (약하게)
    try:
        from scipy import ndimage
        gray = ndimage.gaussian_filter(gray.astype(np.float32), sigma=0.5).astype(np.uint8)
    except ImportError:
        # scipy가 없으면 스킵
        pass
    except Exception:
        pass
    
    # 대비 향상 (CLAHE 스타일)
    gray = gray.astype(np.float32)
    gray_min, gray_max = gray.min(), gray.max()
    if gray_max > gray_min:
        gray = (gray - gray_min) / (gray_max - gray_min) * 255
    gray = gray.astype(np.uint8)
    
    # 적응형 이진화 (여러 임계값 시도)
    # 방법 1: 평균 기반
    threshold1 = np.mean(gray)
    binary1 = (gray > threshold1).astype(np.uint8) * 255
    
    # 방법 2: 중앙값 기반
    threshold2 = np.median(gray)
    binary2 = (gray > threshold2).astype(np.uint8) * 255
    
    # 더 선명한 결과 선택 (검은 배경에 흰 글씨)
    # 검은 픽셀이 더 많은 쪽 선택 (일반적으로 말풍선은 흰 배경)
    black_pixels1 = np.sum(binary1 == 0)
    black_pixels2 = np.sum(binary2 == 0)
    binary = binary1 if black_pixels1 < black_pixels2 else binary2
    
    # 다시 RGB로 변환
    processed = Image.fromarray(binary).convert("RGB")
    
    # 이미지 확대 (OCR 정확도 향상) - 더 크게
    width, height = processed.size
    target_size = 1200
    if width < target_size or height < target_size:
        scale = max(target_size / width, target_size / height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        processed = processed.resize((new_width, new_height), Image.LANCZOS)
    
    return processed


def run_easyocr_on_image(
    reader: "easyocr.Reader",
    img: Image.Image,
    suffix: str,
    debug_dir: Optional[Path] = None,
) -> List[Tuple[str, float, Optional[List[List[int]]]]]:
    if not HAS_EASYOCR or easyocr is None:
        return []

    processed_img = preprocess_image_for_ocr(img)
    temp_path = OUTPUT_DIR / f"ocr_temp_{suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    processed_img.save(temp_path, quality=95)
    if ENABLE_OCR_DEBUG and debug_dir:
        try:
            debug_dir.mkdir(parents=True, exist_ok=True)
            processed_img.save(debug_dir / f"{suffix}_processed.jpg", quality=95)
        except Exception as exc:
            logger.debug("OCR 디버그 저장 실패(%s): %s", suffix, exc)

    try:
        results = reader.readtext(str(temp_path), detail=1, paragraph=False)
    except Exception:
        results = []

    try:
        os.remove(temp_path)
    except Exception:
        pass

    cleaned_results: List[Tuple[str, float, Optional[List[List[int]]]]] = []
    for item in results:
        if isinstance(item, tuple) and len(item) >= 2:
            bbox = item[0]
            text = item[1]
            conf = item[2] if len(item) > 2 else 1.0
            logger.debug("OCR RAW[%s]: conf=%.2f text=%s", suffix, conf, text)
            cleaned_results.append((text, conf, bbox))
    return cleaned_results


def extract_speech_text(image_path: str) -> str:
    global ocr_reader
    if not HAS_EASYOCR:
        return ""

    if ocr_reader is None:
        languages = os.getenv("OCR_LANGS", "ko,en").split(",")
        languages = [lang.strip() for lang in languages if lang.strip()]
        use_gpu = os.getenv("OCR_USE_GPU", "false").lower() == "true"
        try:
            ocr_reader = easyocr.Reader(languages or ["ko", "en"], gpu=use_gpu)
        except Exception as exc:
            logger.warning("EasyOCR 초기화 실패: %s", exc)
            return ""

    try:
        img = Image.open(image_path).convert("RGB")
        debug_dir: Optional[Path] = None
        if ENABLE_OCR_DEBUG:
            debug_dir = OCR_DEBUG_DIR / Path(image_path).stem
            shutil.rmtree(debug_dir, ignore_errors=True)
            debug_dir.mkdir(parents=True, exist_ok=True)

        segments: List[Tuple[str, float, Optional[List[List[int]]]]] = []

        bubble_regions = detect_speech_bubble_regions(img)
        if bubble_regions:
            logger.info(
                "말풍선 후보 %d개 감지 (%s)",
                len(bubble_regions),
                Path(image_path).name,
            )

        if bubble_regions:
            for idx, bbox in enumerate(bubble_regions):
                crop = crop_with_padding(img, bbox, padding=25)
                if ENABLE_OCR_DEBUG and debug_dir:
                    try:
                        crop.save(debug_dir / f"bubble_{idx}_crop.jpg", quality=95)
                    except Exception as exc:
                        logger.debug("OCR 디버그 크롭 저장 실패(%s): %s", image_path, exc)
                crop_debug_dir = (debug_dir / f"bubble_{idx}") if debug_dir else None
                segments.extend(
                    run_easyocr_on_image(
                        ocr_reader,
                        crop,
                        f"bubble_{idx}",
                        debug_dir=crop_debug_dir,
                    )
                )

        if not segments:
            segments.extend(
                run_easyocr_on_image(
                    ocr_reader,
                    img,
                    "full",
                    debug_dir=(debug_dir / "full") if debug_dir else None,
                )
            )

        if not segments:
            try:
                fallback_results = ocr_reader.readtext(str(image_path), detail=1, paragraph=False)
            except Exception:
                fallback_results = []
            for item in fallback_results:
                if isinstance(item, tuple) and len(item) >= 2:
                    bbox = item[0]
                    text = item[1]
                    conf = item[2] if len(item) > 2 else 1.0
                    segments.append((text, conf, bbox))

        filtered: List[Tuple[str, float, Optional[List[List[int]]]]] = []
        for text, confidence, bbox in segments:
            if confidence < 0.2:
                continue
            normalized = normalize_ocr_text(text)
            if not normalized:
                continue
            filtered.append((normalized, confidence, bbox))

        if not filtered:
            # detail=0 paragraph 모드로 추가 시도
            try:
                paragraph_results = ocr_reader.readtext(str(image_path), detail=0, paragraph=True)
            except Exception:
                paragraph_results = []
            for paragraph in paragraph_results:
                normalized = normalize_ocr_text(paragraph)
                if normalized:
                    filtered.append((normalized, 0.5, None))

        if ENABLE_OCR_DEBUG and filtered:
            for idx, (text, conf, _) in enumerate(filtered[:8]):
                logger.info(
                    "OCR 후보 %d (%.2f): %s",
                    idx + 1,
                    conf,
                    text,
                )

        if filtered and any(b for _, _, b in filtered if b):
            filtered.sort(key=lambda item: item[2][0][1] if item[2] else 0)

        unique_texts: List[str] = []
        seen = set()
        for text, _, _ in filtered:
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            unique_texts.append(text)

        result = " ".join(unique_texts).strip()
        if result:
            logger.info("OCR 추출 성공: %s (길이: %d)", result[:60], len(result))
        else:
            logger.warning("OCR 추출 실패: 텍스트를 찾을 수 없음")
        return result
    except Exception as exc:
        logger.warning("OCR 추출 실패(%s): %s", image_path, exc)
        return ""


def split_long_image(image_path: str, max_height: int = 1500) -> List[str]:
    """긴 이미지를 패널 단위로 분할"""
    try:
        img = Image.open(image_path).convert("RGB")
        width, height = img.size
        
        # 높이가 max_height 이하면 분할 불필요
        if height <= max_height:
            return [image_path]
        
        # 패널 경계 감지 (수평선 기반)
        arr = np.array(img.convert("L"))  # 그레이스케일
        horizontal_projection = np.mean(arr, axis=1)
        
        # 패널 경계 찾기 (평균보다 밝은 영역 = 패널 사이 공백)
        threshold = np.mean(horizontal_projection) * 1.1
        panel_boundaries = []
        
        in_blank = False
        for i in range(1, len(horizontal_projection)):
            is_blank = horizontal_projection[i] > threshold
            if not in_blank and is_blank:
                panel_boundaries.append(i)
            in_blank = is_blank
        
        # 경계가 없으면 균등 분할
        if not panel_boundaries:
            num_panels = max(1, height // max_height)
            panel_height = height // num_panels
            panel_boundaries = [panel_height * i for i in range(1, num_panels)]
        
        # 패널 분할
        split_paths = []
        start_y = 0
        
        for end_y in panel_boundaries + [height]:
            if end_y - start_y < 100:  # 너무 작은 패널은 스킵
                continue
            
            panel = img.crop((0, start_y, width, end_y))
            panel_path = OUTPUT_DIR / f"panel_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{len(split_paths)}.jpg"
            panel.save(panel_path, quality=95)
            split_paths.append(str(panel_path))
            start_y = end_y
        
        # 분할된 패널이 없으면 원본 반환
        if not split_paths:
            return [image_path]
        
        logger.info(f"긴 이미지 분할: {height}px → {len(split_paths)}개 패널")
        return split_paths
    except Exception as exc:
        logger.warning(f"이미지 분할 실패({image_path}): {exc}")
        return [image_path]


def describe_image(image_path: str) -> Dict[str, str]:
    init_huggingface_pipelines()
    img = Image.open(image_path).convert("RGB")
    stat = ImageStat.Stat(img)
    mean_rgb = stat.mean
    brightness = sum(mean_rgb) / 3

    color_name = rgb_to_color_name(mean_rgb)
    mood = "화사한" if brightness > 180 else "따뜻한" if brightness > 140 else "차분한"

    arr = np.array(img)
    contrast = arr.std()
    contrast_desc = "선명한 대비" if contrast > 80 else "부드러운 선율"

    base_summary = f"{mood} 분위기의 {color_name} 색감과 {contrast_desc}가 돋보이는 장면"

    caption_en = ""
    speech_text = extract_speech_text(image_path)
    if caption_pipeline:
        try:
            result = caption_pipeline(img)
            if result and isinstance(result, list):
                caption_en = result[0].get("generated_text", "").strip()
        except Exception as exc:
            logger.warning("이미지 캡션 추출 실패(%s): %s", image_path, exc)

    visual_description = translate_text_to_korean(caption_en, base_summary)
    description = speech_text or visual_description
    keywords = [mood, color_name.replace(" ", ""), contrast_desc.replace(" ", "")]

    return {
        "path": image_path,
        "description": description,
        "mood": mood,
        "color": color_name,
        "contrast": contrast_desc,
        "keywords": keywords,
        "caption_en": caption_en,
        "summary": base_summary,
        "speech_text": speech_text,
        "visual_description": visual_description,
    }


def generate_story_and_dialogues(scene_details: List[Dict[str, str]]) -> Dict[str, List[str]]:
    if not scene_details:
        return {
            "story": "이미지를 분석할 수 없어 기본 스토리를 반환합니다.",
            "dialogues": ["의미 있는 장면을 추가해주세요."],
        }

    init_huggingface_pipelines()
    scene_sentences: List[str] = []
    speech_only_sentences: List[str] = []
    for idx, detail in enumerate(scene_details, start=1):
        primary = detail.get("speech_text")
        secondary = detail.get("description") or detail.get("visual_description")
        fallback = detail.get("summary", "")
        chosen = primary or secondary or fallback
        if chosen:
            scene_sentences.append(f"{idx}. {chosen}")
        if primary:
            speech_only_sentences.append(f"{idx}. {primary}")

    descriptions = "\n".join(speech_only_sentences or scene_sentences)

    if HF_TRANSFORMERS_AVAILABLE and hf_text_model and hf_text_tokenizer and descriptions:
        prompt = (
            "당신은 한국어 웹툰 작가입니다. 아래 장면 설명을 참고하여 하나의 이야기를 만들고 "
            "각 장면에 맞는 자연스러운 말풍선 대사를 작성하세요. JSON 형식으로 응답하세요. "
            '{"story": "스토리 요약", "dialogues": ["대사1", "대사2", ...]}\n\n'
            f"장면 설명:\n{descriptions}"
        )
        inputs = hf_text_tokenizer.encode(prompt, return_tensors="pt")
        outputs = hf_text_model.generate(
            inputs,
            max_length=inputs.shape[1] + 200,
            temperature=0.8,
            do_sample=True,
            top_p=0.9,
        )
        decoded = hf_text_tokenizer.decode(outputs[0], skip_special_tokens=True)
        try:
            json_str = decoded[decoded.find("{"):decoded.rfind("}") + 1]
            data = json.loads(json_str)
            dialogues = [str(d).strip() for d in data.get("dialogues", []) if len(str(d).strip()) >= 6]
            if dialogues:
                return {"story": data.get("story", ""), "dialogues": dialogues[:10]}
        except Exception as exc:
            logger.warning("HuggingFace 텍스트 생성 파싱 실패: %s", exc)

    # 폴백: 캡션 기반 규칙 생성
    first = scene_details[0]
    last = scene_details[-1]
    start_line = first.get("speech_text") or first.get("summary", "") or first.get("description")
    end_line = last.get("speech_text") or last.get("summary", "") or last.get("description")
    story = f"{start_line} 분위기로 시작해 {end_line}로 마무리되는 짧은 장면입니다."
    dialogues = []
    for detail in scene_details[:10]:
        caption = detail.get("speech_text") or detail.get("description") or detail.get("summary") or "이 장면을 설명하는 대사가 필요합니다."
        dialogue = f"\"{caption}\""
        dialogues.append(dialogue)
    return {"story": story, "dialogues": dialogues}


def tokenize(text: str) -> List[str]:
    return [token for token in re.split(r"[^0-9가-힣a-zA-Z]+", text.lower()) if len(token) > 1]


def select_images_by_dialogues(
    image_paths: List[str],
    scene_details: List[Dict[str, str]],
    dialogues: List[str],
) -> Tuple[List[str], List[str]]:
    if not image_paths or not dialogues:
        return image_paths, dialogues

    desc_tokens = [
        set(
            tokenize(
                detail.get("speech_text")
                or detail.get("description")
                or detail.get("summary", "")
            )
        )
        for detail in scene_details
    ]
    selected_indices: List[int] = []
    used_images: set[int] = set()

    for dialogue in dialogues:
        dlg_tokens = set(tokenize(dialogue))
        scores = []
        for idx, tokens in enumerate(desc_tokens):
            overlap = len(dlg_tokens & tokens)
            scores.append((idx, overlap))
        scores.sort(key=lambda x: x[1], reverse=True)
        best_idx = next((idx for idx, score in scores if idx not in used_images), scores[0][0])
        selected_indices.append(best_idx)
        used_images.add(best_idx)

    selected_paths = [image_paths[idx] for idx in selected_indices]
    return selected_paths, dialogues[:len(selected_paths)]


def ensure_tts_dependencies():
    if not TTS_AVAILABLE:
        raise HTTPException(
            status_code=500,
            detail="음성 합성을 위한 MeloTTS, gTTS 또는 macOS `say` 명령이 필요합니다. `pip install melo-tts` 또는 `pip install gTTS` 를 실행하거나 macOS라면 say 명령을 활성화해주세요.",
        )


def convert_to_wav(input_path: Path, output_path: Path):
    cmd = ["ffmpeg", "-y", "-i", str(input_path), str(output_path)]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def get_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate)


def synthesize_text(text: str, speaker_id: Optional[str] = None, speed: float = 1.0) -> Tuple[str, float]:
    """
    텍스트를 음성으로 변환
    
    Args:
        text: 변환할 텍스트
        speaker_id: MeloTTS 스피커 ID (None이면 기본 스피커 사용)
        speed: 음성 속도 (1.0이 기본)
    
    Returns:
        (오디오 파일 경로, 오디오 길이(초))
    """
    ensure_tts_dependencies()
    text = text.strip()
    if not text:
        raise ValueError("빈 텍스트는 음성 합성할 수 없습니다.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    wav_path = OUTPUT_DIR / f"tts_{timestamp}.wav"

    # MeloTTS-Korean 우선 사용
    if HAS_MELO and melo_tts_model is not None:
        try:
            # 스피커 ID 확인
            if speaker_id is None:
                # 기본 스피커 ID 사용 (KR 언어의 첫 번째 스피커)
                speaker_ids = melo_tts_model.hps.data.spk2id
                if 'KR' in speaker_ids:
                    speaker_id = speaker_ids['KR']
                else:
                    # KR이 없으면 첫 번째 스피커 사용
                    speaker_id = list(speaker_ids.values())[0] if speaker_ids else 0
            
            # 음성 생성
            melo_tts_model.tts_to_file(text, speaker_id, str(wav_path), speed=speed)
            logger.info(f"MeloTTS로 음성 생성 완료: {wav_path}")
        except Exception as e:
            logger.warning(f"MeloTTS 음성 생성 실패: {str(e)}, gTTS로 폴백")
            # MeloTTS 실패 시 gTTS로 폴백
            if HAS_GTTS:
                tmp_mp3 = OUTPUT_DIR / f"tts_{timestamp}.mp3"
                tts = gTTS(text=text, lang="ko")
                tts.save(tmp_mp3)
                convert_to_wav(tmp_mp3, wav_path)
                os.remove(tmp_mp3)
            else:
                raise RuntimeError(f"MeloTTS 실패 및 gTTS 사용 불가: {str(e)}")
    elif HAS_GTTS:
        # gTTS 사용 (MeloTTS가 없는 경우)
        tmp_mp3 = OUTPUT_DIR / f"tts_{timestamp}.mp3"
        tts = gTTS(text=text, lang="ko")
        tts.save(tmp_mp3)
        convert_to_wav(tmp_mp3, wav_path)
        os.remove(tmp_mp3)
    elif SAY_COMMAND:
        # macOS say 명령어 사용
        tmp_aiff = OUTPUT_DIR / f"tts_{timestamp}.aiff"
        cmd = [SAY_COMMAND, "-o", str(tmp_aiff), "--data-format=LEF32@16000", text]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        convert_to_wav(tmp_aiff, wav_path)
        os.remove(tmp_aiff)
    else:
        raise RuntimeError("사용 가능한 음성 합성기가 없습니다.")

    duration = get_wav_duration(wav_path)
    return str(wav_path), duration


def generate_dialogue_audio(dialogues: List[str]) -> List[Dict[str, float]]:
    files = []
    for idx, dialogue in enumerate(dialogues):
        try:
            audio_path, duration = synthesize_text(dialogue)
            files.append({"path": audio_path, "duration": duration})
            logger.info("TTS 생성 완료 (%d/%d): %.2f초", idx + 1, len(dialogues), duration)
        except Exception as exc:
            logger.warning("TTS 생성 실패 (%s): %s", dialogue[:20], exc)
    return files


def wrap_text(text: str, width: int = 20) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def merge_audio_clips(audio_meta: List[Dict[str, float]]) -> Optional[str]:
    if not audio_meta:
        return None

    output = OUTPUT_DIR / f"webtoon_{datetime.now().strftime('%Y%m%d_%H%M%S')}_audio.wav"

    if HAS_PYDUB:
        combined = AudioSegment.silent(duration=0)
        for meta in audio_meta:
            seg = AudioSegment.from_file(meta["path"])
            combined += seg
        combined.export(output, format="wav")
        return str(output)

    # pydub이 없을 때 단순 연결
    first_params = None
    with wave.open(str(output), "wb") as out_wav:
        for idx, meta in enumerate(audio_meta):
            with wave.open(meta["path"], "rb") as wav_file:
                if idx == 0:
                    first_params = wav_file.getparams()
                    out_wav.setparams(first_params)
                frames = wav_file.readframes(wav_file.getnframes())
                out_wav.writeframes(frames)
    return str(output)


def create_webtoon_shorts_with_audio(
    image_paths: List[str],
    dialogues: List[str],
    audio_meta: List[Dict[str, float]],
) -> str:
    if not image_paths:
        raise HTTPException(status_code=400, detail="이미지가 부족합니다.")

    frames = []
    fps = 30
    # YouTube Shorts 비율: 9:16 (1080x1920)
    video_width = 1080
    video_height = 1920
    
    font_path = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
    try:
        # 큰 글씨로 변경 (예시처럼 명확하게)
        font = ImageFont.truetype(font_path, 80)
    except Exception:
        font = ImageFont.load_default()

    for idx, img_path in enumerate(image_paths):
        # 원본 이미지 로드
        original_img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = original_img.size
        
        # 세로형 비율에 맞게 리사이즈 (비율 유지하면서 9:16에 맞춤)
        target_ratio = video_height / video_width  # 1920/1080 = 1.777...
        img_ratio = orig_h / orig_w
        
        if img_ratio > target_ratio:
            # 이미지가 더 세로로 길면 높이 기준
            new_h = video_height
            new_w = int(video_height / img_ratio)
        else:
            # 이미지가 더 가로로 길면 너비 기준
            new_w = video_width
            new_h = int(video_width * img_ratio)
        
        img = original_img.resize((new_w, new_h), Image.LANCZOS)
        
        # 9:16 캔버스 생성 (검은 배경)
        canvas = Image.new("RGB", (video_width, video_height), (0, 0, 0))
        
        # 이미지를 중앙에 배치
        x_offset = (video_width - new_w) // 2
        y_offset = (video_height - new_h) // 2
        canvas.paste(img, (x_offset, y_offset))
        
        text = dialogues[idx] if idx < len(dialogues) else ""

        if text:
            draw = ImageDraw.Draw(canvas)
            # 텍스트를 더 넓게 표시 (예시처럼 큰 글씨)
            wrapped = wrap_text(text, width=12)
            text_bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=10)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            
            # 텍스트를 화면 상단 중앙에 배치 (예시처럼)
            padding = 30
            text_x = (video_width - text_w) / 2
            text_y = 100  # 상단에서 100px 아래
            
            # 반투명 배경 (말풍선 스타일)
            rect = [
                text_x - padding,
                text_y - padding,
                text_x + text_w + padding,
                text_y + text_h + padding
            ]
            # 둥근 모서리 효과를 위한 마스크 (간단한 버전)
            draw.rectangle(rect, fill=(0, 0, 0, 200))
            
            # 흰색 큰 글씨로 표시
            draw.multiline_text(
                (text_x, text_y),
                wrapped,
                font=font,
                fill=(255, 255, 255),
                spacing=10,
                align="center",
            )
        
        img = canvas

        audio_duration = audio_meta[idx]["duration"] if idx < len(audio_meta) else 0
        frame_duration = max(2.0, min(5.0, audio_duration or 3.0))
        repeat = max(1, int(frame_duration * fps))
        frame_array = np.array(img)
        for _ in range(repeat):
            frames.append(frame_array)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = OUTPUT_DIR / f"webtoon_{timestamp}.mp4"

    with imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)

    audio_path = merge_audio_clips(audio_meta)
    if audio_path:
        final_path = OUTPUT_DIR / f"webtoon_{timestamp}_final.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            audio_path,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(final_path),
        ]
        subprocess.run(cmd, check=True)
        video_path.unlink(missing_ok=True)
        return str(final_path)
    return str(video_path)


def cleanup_paths(paths: List[str]):
    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass


# ======================
# FastAPI 라우트
# ======================

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(read_template())


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "webtoon_shorts",
        "openai": bool(openai_client),
        "melotts": HAS_MELO and melo_tts_model is not None,
        "gtts": HAS_GTTS,
        "say": bool(SAY_COMMAND),
        "tts_available": TTS_AVAILABLE,
    }


@app.post("/tts")
async def tts_endpoint(request: dict):
    """
    텍스트를 음성으로 변환하는 엔드포인트
    
    Body:
        {
            "text": "합성할 텍스트",
            "speaker_id": "KR" (선택사항, MeloTTS용),
            "speed": 1.0 (선택사항, 기본값: 1.0)
        }
    
    Returns:
        {
            "status": "success",
            "audio_file": "오디오 파일 경로",
            "audio_url": "다운로드 URL",
            "duration": 오디오 길이(초)
        }
    """
    try:
        text = request.get("text", "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="텍스트를 입력해주세요.")
        
        speaker_id = request.get("speaker_id", None)
        speed = request.get("speed", 1.0)
        
        # 음성 합성
        audio_path, duration = synthesize_text(text, speaker_id=speaker_id, speed=speed)
        
        # 상대 경로로 변환
        audio_path_obj = Path(audio_path)
        relative_path = audio_path_obj.relative_to(OUTPUT_DIR)
        
        return {
            "status": "success",
            "audio_file": str(audio_path),
            "audio_url": f"/download-audio?path={relative_path}",
            "duration": duration
        }
    except Exception as e:
        logger.error(f"TTS 엔드포인트 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=f"음성 합성 실패: {str(e)}")


@app.get("/favicon.ico")
async def favicon():
    """Favicon 응답"""
    from fastapi.responses import Response as FastAPIResponse
    return FastAPIResponse(status_code=204)  # No Content


@app.get("/download-video")
async def download_video(path: str = Query(..., description="다운로드할 비디오 경로")):
    requested = Path(path).resolve()
    if not requested.exists():
        raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다.")
    if OUTPUT_DIR not in requested.parents:
        raise HTTPException(status_code=400, detail="허용되지 않은 경로입니다.")
    return FileResponse(requested, media_type="video/mp4", filename=requested.name)


@app.get("/download-audio")
async def download_audio(path: str = Query(..., description="다운로드할 오디오 경로")):
    """오디오 파일 다운로드 엔드포인트"""
    requested = Path(path).resolve()
    if not requested.exists():
        raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다.")
    if OUTPUT_DIR not in requested.parents:
        raise HTTPException(status_code=400, detail="허용되지 않은 경로입니다.")
    return FileResponse(
        requested,
        media_type="audio/wav",
        filename=requested.name,
        headers={"Content-Disposition": f'inline; filename="{requested.name}"'}
    )


def extract_text_from_file(file_path: Path) -> str:
    """파일에서 텍스트 추출 (.txt, .docx, .hwp 지원)"""
    suffix = file_path.suffix.lower()
    
    if suffix == ".txt":
        try:
            # 여러 인코딩 시도
            for encoding in ["utf-8", "cp949", "euc-kr", "latin-1"]:
                try:
                    return file_path.read_text(encoding=encoding)
                except UnicodeDecodeError:
                    continue
            # 모두 실패하면 바이너리 모드로 읽기
            return file_path.read_bytes().decode("utf-8", errors="ignore")
        except Exception as exc:
            logger.warning(f"텍스트 파일 읽기 실패: {exc}")
            return ""
    
    elif suffix == ".docx":
        try:
            from docx import Document
            doc = Document(file_path)
            return "\n".join([para.text for para in doc.paragraphs])
        except ImportError:
            logger.warning("python-docx가 설치되지 않았습니다. pip install python-docx")
            return ""
        except Exception as exc:
            logger.warning(f"DOCX 파일 읽기 실패: {exc}")
            return ""
    
    elif suffix == ".hwp":
        try:
            import olefile
            import zlib
            import struct
            
            if not olefile.isOleFile(file_path):
                return ""
            
            with olefile.OleFileIO(file_path) as ole:
                if "BodyText" in ole.listdir():
                    stream = ole.openstream("BodyText/Section0")
                    data = stream.read()
                    # HWP 파일 파싱 (간단한 버전)
                    # 실제로는 더 복잡한 파싱이 필요
                    text = data.decode("utf-16-le", errors="ignore")
                    return text
        except ImportError:
            logger.warning("olefile가 설치되지 않았습니다. pip install olefile")
            return ""
        except Exception as exc:
            logger.warning(f"HWP 파일 읽기 실패: {exc}")
            return ""
    
    return ""


def summarize_text(text: str, max_length: int = 2000) -> str:
    """텍스트를 요약하는 함수"""
    if not text or not text.strip():
        return ""
    
    text = text.strip()
    
    # 텍스트가 짧으면 요약 불필요
    if len(text) <= max_length:
        return text
    
    # OpenAI를 사용한 요약
    if openai_client:
        try:
            logger.info(f"텍스트 요약 시작: 원본 길이 {len(text)}자")
            
            # 텍스트가 너무 길면 청크로 나눠서 요약
            chunk_size = 8000  # GPT가 처리할 수 있는 크기
            chunks = []
            
            if len(text) > chunk_size:
                # 문장 단위로 나누기
                sentences = re.split(r'[.!?。！？]\s+', text)
                current_chunk = ""
                
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) < chunk_size:
                        current_chunk += sentence + ". "
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence + ". "
                
                if current_chunk:
                    chunks.append(current_chunk.strip())
            else:
                chunks = [text]
            
            # 각 청크 요약
            summarized_chunks = []
            for i, chunk in enumerate(chunks):
                try:
                    response = openai_client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {
                                "role": "system",
                                "content": "너는 전문 요약가입니다. 주어진 텍스트의 핵심 내용을 간결하고 명확하게 요약해주세요. 원문의 중요한 정보와 맥락을 유지하면서 자연스러운 한국어로 요약해주세요."
                            },
                            {
                                "role": "user",
                                "content": f"다음 텍스트를 요약해주세요:\n\n{chunk}"
                            }
                        ],
                        max_tokens=min(1000, max_length // len(chunks) + 200),
                        temperature=0.3
                    )
                    summary = response.choices[0].message.content.strip()
                    if summary:
                        summarized_chunks.append(summary)
                        logger.info(f"청크 {i+1}/{len(chunks)} 요약 완료: {len(summary)}자")
                except Exception as exc:
                    logger.warning(f"청크 {i+1} 요약 실패: {exc}")
                    # 요약 실패 시 원본 청크 사용 (일부만)
                    summarized_chunks.append(chunk[:max_length // len(chunks)])
            
            # 요약된 청크들을 합치고, 필요시 다시 요약
            combined_summary = " ".join(summarized_chunks)
            
            # 최종 요약이 여전히 길면 한 번 더 요약
            if len(combined_summary) > max_length:
                try:
                    response = openai_client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {
                                "role": "system",
                                "content": "너는 전문 요약가입니다. 주어진 요약본을 더욱 간결하게 핵심만 추려서 요약해주세요."
                            },
                            {
                                "role": "user",
                                "content": f"다음 내용을 {max_length}자 이내로 더욱 간결하게 요약해주세요:\n\n{combined_summary}"
                            }
                        ],
                        max_tokens=max_length // 2,
                        temperature=0.3
                    )
                    final_summary = response.choices[0].message.content.strip()
                    if final_summary:
                        combined_summary = final_summary
                except Exception as exc:
                    logger.warning(f"최종 요약 실패: {exc}")
                    # 실패 시 앞부분만 사용
                    combined_summary = combined_summary[:max_length]
            
            logger.info(f"텍스트 요약 완료: {len(text)}자 → {len(combined_summary)}자")
            return combined_summary[:max_length]
            
        except Exception as exc:
            logger.error(f"텍스트 요약 실패: {exc}")
            # 요약 실패 시 원본 텍스트의 앞부분 반환
            return text[:max_length]
    
    # OpenAI가 없으면 간단한 요약 (앞부분 + 뒷부분)
    if len(text) > max_length:
        # 앞부분과 뒷부분을 합쳐서 반환
        front = text[:max_length // 2]
        back = text[-max_length // 2:]
        return f"{front}... [중간 내용 생략] ...{back}"
    
    return text


@app.post("/upload-text")
async def upload_text(file: UploadFile = File(...)):
    """텍스트 파일을 업로드하고 오디오로 변환"""
    try:
        # 파일 확장자 확인
        suffix = Path(file.filename).suffix.lower()
        if suffix not in [".txt", ".docx", ".hwp"]:
            raise HTTPException(
                status_code=400,
                detail=f"지원하지 않는 파일 형식입니다. (.txt, .docx, .hwp만 지원)"
            )
        
        # 파일 저장
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        file_path = UPLOAD_DIR / f"text_{timestamp}{suffix}"
        content = await file.read()
        file_path.write_bytes(content)
        
        # 텍스트 추출
        original_text = extract_text_from_file(file_path)
        if not original_text or not original_text.strip():
            raise HTTPException(
                status_code=400,
                detail="파일에서 텍스트를 추출할 수 없습니다."
            )
        
        original_length = len(original_text.strip())
        logger.info(f"원본 텍스트 추출 완료: {original_length}자")
        
        # 텍스트 요약
        summarized_text = summarize_text(original_text.strip(), max_length=2000)
        if not summarized_text:
            raise HTTPException(
                status_code=500,
                detail="텍스트 요약에 실패했습니다."
            )
        
        summarized_length = len(summarized_text)
        logger.info(f"텍스트 요약 완료: {original_length}자 → {summarized_length}자")
        
        # 요약된 텍스트로 TTS 생성
        try:
            audio_path, duration = synthesize_text(summarized_text)
        except Exception as exc:
            logger.error(f"TTS 생성 실패: {exc}")
            raise HTTPException(
                status_code=500,
                detail=f"음성 합성 실패: {str(exc)}"
            )
        
        # 업로드 파일 삭제
        try:
            file_path.unlink()
        except Exception:
            pass
        
        return {
            "status": "success",
            "message": "오디오 생성 완료",
            "audio_file": audio_path,
            "duration": duration,
            "original_length": original_length,
            "summarized_length": summarized_length,
            "summary": summarized_text[:500] + "..." if len(summarized_text) > 500 else summarized_text
        }
        
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("텍스트 업로드 처리 실패: %s", exc)
        raise HTTPException(status_code=500, detail=f"처리 실패: {str(exc)}")


@app.post("/upload-image")
async def upload_image(
    file: UploadFile = File(...),
    description: str = None
):
    """이미지를 업로드하고 비디오로 변환 (기본 구현)"""
    try:
        # 파일 확장자 확인
        suffix = Path(file.filename).suffix.lower()
        if suffix not in [".jpg", ".jpeg", ".png", ".webp"]:
            raise HTTPException(
                status_code=400,
                detail=f"지원하지 않는 이미지 형식입니다. (.jpg, .jpeg, .png, .webp만 지원)"
            )
        
        # 파일 저장
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        file_path = UPLOAD_DIR / f"image_{timestamp}{suffix}"
        content = await file.read()
        file_path.write_bytes(content)
        
        # 이미지 분석 및 비디오 생성은 나중에 구현
        # 현재는 기본 응답만 반환
        return {
            "status": "processing",
            "message": "이미지 업로드 완료. 비디오 생성 기능은 준비 중입니다.",
            "filename": file.filename,
            "task_id": str(file_path)
        }
        
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("이미지 업로드 처리 실패: %s", exc)
        raise HTTPException(status_code=500, detail=f"처리 실패: {str(exc)}")


@app.post("/generate-webtoon-shorts")
async def generate_webtoon_shorts(files: List[UploadFile] = File(...)):
    if not files or len(files) < 2:
        raise HTTPException(status_code=400, detail="최소 2개 이상의 이미지를 업로드해주세요.")

    saved_paths = []
    try:
        for upload in files:
            suffix = Path(upload.filename).suffix.lower()
            if suffix not in [".jpg", ".jpeg", ".png", ".webp"]:
                raise HTTPException(status_code=400, detail=f"지원하지 않는 확장자: {suffix}")
            file_path = UPLOAD_DIR / f"webtoon_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}{suffix}"
            content = await upload.read()
            file_path.write_bytes(content)
            
            # 긴 이미지 분할 (높이가 2000px 이상이면 자동 분할)
            split_images = split_long_image(str(file_path))
            saved_paths.extend(split_images)
            
            # 원본이 분할되었다면 원본 파일은 삭제
            if len(split_images) > 1:
                try:
                    os.remove(str(file_path))
                except:
                    pass

        scene_details = [describe_image(path) for path in saved_paths]
        story_data = generate_story_and_dialogues(scene_details)
        story = story_data.get("story", "")
        dialogues = story_data.get("dialogues", [])

        if not dialogues:
            raise HTTPException(status_code=500, detail="대사를 생성하지 못했습니다.")

        selected_images, matched_dialogues = select_images_by_dialogues(saved_paths, scene_details, dialogues)
        audio_meta = generate_dialogue_audio(matched_dialogues)

        usable_count = min(len(selected_images), len(matched_dialogues), len(audio_meta))
        if usable_count == 0:
            raise HTTPException(status_code=500, detail="사용 가능한 음성 데이터를 생성하지 못했습니다.")

        selected_images = selected_images[:usable_count]
        matched_dialogues = matched_dialogues[:usable_count]
        audio_meta = audio_meta[:usable_count]

        if not audio_meta:
            raise HTTPException(status_code=500, detail="음성 생성에 실패했습니다.")

        video_path = create_webtoon_shorts_with_audio(selected_images, matched_dialogues, audio_meta)

        cleanup_paths([meta["path"] for meta in audio_meta])
        # 선택되지 않은 이미지와 분할된 패널 이미지 정리
        cleanup_paths([p for p in saved_paths if p not in selected_images])
        # 분할된 패널 중 사용되지 않은 것들도 정리
        for path in saved_paths:
            if "panel_" in path and path not in selected_images:
                try:
                    os.remove(path)
                except:
                    pass

        return {
            "status": "success",
            "message": "웹툰 숏츠 생성 완료",
            "video_path": video_path,
            "story": story,
            "dialogues": matched_dialogues,
            "image_count": len(selected_images),
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("웹툰 숏츠 생성 실패: %s", exc)
        raise HTTPException(status_code=500, detail=f"생성 실패: {exc}")
    finally:
        # 업로드 원본 정리
        for path in saved_paths:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("file_tts_server:app", host=HOST, port=PORT, reload=False)

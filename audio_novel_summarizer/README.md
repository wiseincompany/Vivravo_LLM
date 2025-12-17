# Audio Novel Voice-Preserving Summarization System

오디오 소설을 입력받아 텍스트로 변환하고, 요약한 뒤, 원본 목소리를 복제하여 요약된 내용을 다시 읽어주는 시스템입니다.

## 시스템 구조

```
입력 오디오 → STT (Whisper) → LLM (요약) → TTS (XTTS-v2, Voice Cloning) → 출력 오디오
```

## 주요 기능

1. **STT (Speech-to-Text)**: `openai/whisper-large-v3`를 사용하여 오디오를 텍스트로 변환
2. **LLM (Summarization)**: OpenAI API를 사용하여 텍스트 요약 (로컬 모델로 교체 가능)
3. **TTS (Text-to-Speech)**: `coqui/XTTS-v2`를 사용하여 원본 목소리로 요약된 내용을 음성 생성

## 메모리 최적화

- 각 단계(STT → Summary → TTS)가 끝날 때마다 모델을 메모리에서 해제
- 순차 처리 방식으로 GPU 메모리(12-16GB)에서도 안정적으로 동작
- `torch.cuda.empty_cache()`, `gc.collect()`를 적절히 사용

## 설치

```bash
# 가상 환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

## 설정

1. `.env.example`을 `.env`로 복사
2. `.env` 파일에 OpenAI API 키 설정:

```bash
cp .env.example .env
# .env 파일 편집하여 OPENAI_API_KEY 설정
```

## 사용 방법

### 기본 사용

```bash
python main.py input_audio.wav
```

### 출력 파일 지정

```bash
python main.py input_audio.wav -o output_summary.wav
```

### 언어 지정

```bash
python main.py input_audio.wav -l en  # 영어
python main.py input_audio.wav -l ko  # 한국어 (기본값)
```

### 지원 언어

- `ko`: 한국어
- `en`: 영어
- `es`: 스페인어
- `fr`: 프랑스어
- `de`: 독일어
- `it`: 이탈리아어
- `pt`: 포르투갈어
- `pl`: 폴란드어
- `tr`: 터키어
- `ru`: 러시아어
- `nl`: 네덜란드어
- `cs`: 체코어
- `ar`: 아랍어
- `zh-cn`: 중국어
- `ja`: 일본어
- `hu`: 헝가리어

## 출력 파일

처리 완료 후 다음 파일들이 생성됩니다:

- `{input_name}_summary.wav`: 요약된 오디오 (최종 출력)
- `{input_name}_transcript.txt`: 원본 오디오의 전사본
- `{input_name}_summary.txt`: 요약된 텍스트

## 모델 정보

### STT: Whisper Large V3
- **모델**: `openai/whisper-large-v3`
- **라이브러리**: Hugging Face `transformers`
- **용도**: 다국어 음성 인식

### LLM: OpenAI API
- **기본 모델**: `gpt-4o-mini` (코드에서 변경 가능)
- **대체 모델**: `gpt-4`, `gpt-3.5-turbo` 등
- **모듈화**: `summarize_text()` 함수를 수정하여 로컬 모델로 교체 가능

### TTS: XTTS-v2
- **모델**: `tts_models/multilingual/multi-dataset/xtts_v2`
- **라이브러리**: Coqui `TTS`
- **기능**: Voice Cloning (원본 목소리 복제)
- **다국어 지원**: 17개 언어

## 메모리 요구사항

- **최소**: GPU 12GB VRAM
- **권장**: GPU 16GB VRAM
- **CPU**: 동작 가능하나 매우 느림

## 문제 해결

### CUDA Out of Memory 오류
- `DEVICE=cpu`로 설정하여 CPU 모드로 실행
- 또는 더 작은 모델 사용 (예: `whisper-medium`)

### OpenAI API 오류
- `.env` 파일에 올바른 API 키가 설정되어 있는지 확인
- API 키의 사용량 한도 확인

### TTS 모델 다운로드 실패
- 인터넷 연결 확인
- Coqui TTS 모델 저장소 접근 권한 확인

## 라이선스

이 프로젝트는 오픈소스 라이브러리들을 사용합니다:
- Whisper: MIT License
- XTTS-v2: MPL 2.0 License
- OpenAI API: OpenAI Terms of Service


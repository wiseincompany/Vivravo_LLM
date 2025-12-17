# 빠른 시작 가이드

## 1단계: 환경 설정

### 가상 환경 생성 및 활성화
```bash
cd /Users/jinseongkim/wiseinc_LLM/vivravo_LLM/audio_novel_summarizer

# 가상 환경 생성
python3 -m venv venv

# 가상 환경 활성화
source venv/bin/activate  # macOS/Linux
# 또는 Windows: venv\Scripts\activate
```

### 의존성 설치
```bash
pip install -r requirements.txt
```

## 2단계: 환경 변수 설정

### .env 파일 생성
```bash
# .env 파일 생성
cat > .env << EOF
OPENAI_API_KEY=your_openai_api_key_here
DEVICE=cuda
EOF
```

또는 직접 편집:
```bash
nano .env  # 또는 vim, code 등
```

`.env` 파일 내용:
```env
OPENAI_API_KEY=sk-your-api-key-here
DEVICE=cuda  # 또는 cpu
```

## 3단계: 실행

### 기본 사용법
```bash
python main.py input_audio.wav
```

### 옵션 사용
```bash
# 출력 파일 지정
python main.py input_audio.wav -o output_summary.wav

# 언어 지정
python main.py input_audio.wav -l ko  # 한국어
python main.py input_audio.wav -l en  # 영어
```

## 예시

```bash
# 예시 1: 기본 실행
python main.py ../outputs/비브라보_사운드트랙_summary_key_sentences.wav

# 예시 2: 출력 파일 지정
python main.py input.wav -o my_summary.wav

# 예시 3: 영어 오디오 처리
python main.py english_audio.wav -l en
```

## 출력 파일

처리 완료 후 다음 파일들이 생성됩니다:
- `{input_name}_summary.wav`: 요약된 오디오 (원본 목소리로 생성)
- `{input_name}_transcript.txt`: 원본 오디오의 전사본
- `{input_name}_summary.txt`: 요약된 텍스트

## 문제 해결

### CUDA Out of Memory
```bash
# CPU 모드로 실행
export DEVICE=cpu
python main.py input.wav
```

### OpenAI API 오류
- `.env` 파일에 올바른 API 키가 있는지 확인
- API 키 사용량 한도 확인

### 모델 다운로드
- 첫 실행 시 모델이 자동으로 다운로드됩니다
- 인터넷 연결이 필요합니다


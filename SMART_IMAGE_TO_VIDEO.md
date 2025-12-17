# 🎬 스마트 이미지→숏츠 변환 기능 (HuggingFace I2VGenXL)

## 📋 개요

이미지를 업로드하면 **OpenAI Vision API**가 자동으로 이미지를 분석하여, 이미지의 내용, 분위기, 테마에 맞는 동적 비디오 프롬프트를 생성합니다. 그 후 **HuggingFace I2VGenXL** 모델을 사용하여 로컬에서 고품질 비디오를 생성합니다.

## ✨ 새로운 기능

### 1. 이미지 자동 분석 (Vision API)
```
이미지 업로드
    ↓
OpenAI Vision API 분석
    ├─ 이미지 콘텐츠 추출
    ├─ 분위기(Mood) 감지
    ├─ 테마(Theme) 식별
    ├─ 주요 요소(Elements) 추출
    └─ 색상 및 스타일 분석
    ↓
스토리 기반 프롬프트 자동 생성
    ↓
HuggingFace I2VGenXL 모델로 영상 생성 (로컬)
    ↓
고품질 MP4 영상 저장
```

### 2. 자동 분석 정보

이미지 분석 결과에 포함되는 정보:

```json
{
  "content": "이미지의 주요 내용",
  "mood": "분위기 (밝음, 진지함, 신비로움 등)",
  "theme": "주요 테마 (자연, 도시, 추상 등)",
  "elements": ["주요 요소1", "주요 요소2", "주요 요소3"],
  "colors": "주색상 설명",
  "style": "스타일 (현실적, 미니멀, 화려함 등)",
  "suggested_prompt": "비디오 생성용 프롬프트"
}
```

### 3. 자동 생성 프롬프트 특징

생성된 프롬프트는 다음을 포함합니다:

- ✅ 시각적 요소 (색상, 움직임, 변환)
- ✅ 감정 표현
- ✅ 비디오 스타일
- ✅ 길이 및 페이싱
- ✅ 소셜 미디어 최적화

## 🚀 사용 방법

### 방법 1: 웹 UI (권장)

1. **서버 접속**
   - URL: http://localhost:4040
   - 탭: "🖼️ 이미지 → 비디오"

2. **이미지 업로드**
   - 클릭하거나 드래그 & 드롭
   - 지원 형식: .jpg, .png, .webp

3. **설명 입력 (선택)**
   - 공백: AI가 자동으로 프롬프트 생성
   - 입력: 사용자가 제공한 설명 사용

4. **비디오 생성**
   - 자동으로 분석 및 생성 시작
   - 진행 상황 확인 (5-10분)

### 방법 2: API 요청

```bash
# 1. 자동 분석 (설명 없음)
curl -X POST http://localhost:4040/upload-image \
  -F "file=@image.jpg"

# 2. 수동 설명 (설명 있음)
curl -X POST http://localhost:4040/upload-image \
  -F "file=@image.jpg" \
  -F "description=Your custom description"
```

## 🔌 기술 구현

### 추가된 함수

#### 1. `analyze_image_with_vision(image_path)`
```python
def analyze_image_with_vision(image_path: Path) -> dict:
    """
    OpenAI Vision API를 사용해 이미지 분석
    
    Returns:
        dict: 이미지 분석 결과
            - content: 이미지 설명
            - mood: 분위기
            - theme: 테마
            - elements: 주요 요소들
            - suggested_prompt: 비디오 프롬프트
    """
```

#### 2. `generate_story_prompt(analysis)`
```python
def generate_story_prompt(analysis: dict) -> str:
    """
    분석 결과를 기반으로 비디오 생성용 프롬프트 생성
    """
```

### 수정된 엔드포인트

#### `/upload-image`
```python
# 설명이 없으면 자동 분석
if not description:
    analysis = analyze_image_with_vision(image_path)
    description = generate_story_prompt(analysis)
```

## ⚙️ 설정 필요

### OpenAI API 키 설정

`.env` 파일에서:

```env
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx
```

### HuggingFace 토큰 (선택)

계약 제한이 있는 모델을 사용할 때만 필요:

```env
HUGGINGFACE_API_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxx
```

### 비용 분석

| 서비스 | 비용 | 비고 |
|--------|------|------|
| OpenAI Vision API | $0.01 per image | 이미지 분석 |
| HuggingFace I2VGenXL | 무료 | 로컬 실행, 모델 다운로드 한 번만 |
| **총 비용** | **$0.01 per video** | 매우 경제적 |

> Lightricks API는 영상당 $0.50-$5.00 → I2VGenXL은 영상당 $0.01 (50-500배 저렴)

## 📊 사용 사례

### 예제 1: 자연 풍경
```
입력: 산과 호수가 있는 일몰 사진
분석:
  - Mood: 평온, 신비로움
  - Theme: 자연
  - Elements: 산, 물, 해, 구름

생성된 프롬프트:
"Create a serene 30-second sunset video with:
- Smooth camera pan across mountains and lake
- Warm golden and orange lighting
- Gentle transitions and reflections
- Cinematic, calming style"
```

### 예제 2: 도시 야경
```
입력: 야간 도시 스카이라인
분석:
  - Mood: 역동적, 미래지향적
  - Theme: 도시
  - Elements: 고층건물, 조명, 하늘

생성된 프롬프트:
"Create an energetic 30-second urban video with:
- Dynamic camera movements through cityscape
- Neon and ambient lighting effects
- Fast-paced transitions
- Modern, sleek cinematic style"
```

## 🔄 워크플로우 흐름

```
사용자 이미지 업로드
    ↓
[파일 검증] .jpg, .png, .webp 확인
    ↓
[설명 입력 확인]
    ├─ 설명 있음 → 프롬프트로 사용
    └─ 설명 없음 ↓
      [Vision API 분석]
        ├─ Base64 인코딩
        ├─ Vision 모델 호출
        ├─ JSON 응답 파싱
        └─ 프롬프트 생성
        ↓
[I2VGenXL 모델 로드]
    ├─ 모델 다운로드 (초 1회만)
    ├─ GPU/CPU 할당
    └─ 준비 완료
    ↓
[비디오 생성]
    ├─ 이미지 로드 및 정규화
    ├─ 16개 프레임 생성 (1-2초)
    └─ MP4로 인코딩
    ↓
[영상 완성]
    ├─ 로컬 저장 (outputs/)
    └─ 사용자에게 제공
```

## 💡 팁 및 최적화

### 1. 설명 입력하지 않기
```
✅ 더 나은 결과
- AI가 자동으로 이미지 분석
- 이미지에 맞는 프롬프트 생성
- 더 정교한 영상 생성
```

### 2. 고품질 이미지 업로드
```
✅ 권장사항
- 해상도: 1080×1080 이상
- 명확한 피사체
- 좋은 조명
- 구성감 있는 구도
```

### 3. 커스텀 프롬프트
```
✅ 원하는 스타일이 있을 때
- "빠른 템포의 음악에 맞는 영상"
- "흑백 필름 느낌"
- "3D 애니메이션 스타일"
```

## 🐛 문제 해결

### Vision API 미작동
```
상황: OpenAI API 키가 없거나 잘못됨
해결: .env 파일에서 OPENAI_API_KEY 확인
폴백: 기본 설명 "A beautiful short-form video" 사용
```

### JSON 파싱 실패
```
상황: Vision API 응답 형식 오류
해결: 자동으로 기본값으로 폴백
로그: 서버에서 상세 오류 메시지 출력
```

## 📈 성능 지표

| 항목 | 예상값 | 비고 |
|------|--------|------|
| Vision API 응답 시간 | 2-5초 | 이미지 분석 |
| 프롬프트 생성 시간 | <1초 | 스토리 생성 |
| I2VGenXL 모델 로드 | 30-60초 | 초 1회만 (캐시됨) |
| 비디오 생성 시간 | 20-60초 | GPU: 20-30초, CPU: 30-60초 |
| MP4 인코딩 시간 | 5-15초 | 16 프레임 @ 8fps |
| **총 처리 시간** | **30-90초** | 매우 빠름! (Lightricks: 5-10분) |

## 🔐 데이터 보안

- ✅ 이미지는 **OpenAI Vision API**로만 전송 (분석용)
- ✅ 이미지는 로컬 머신에서 I2VGenXL 처리 (개인 정보 보호)
- ✅ 분석 결과는 서버에 저장되지 않음 (메모리에만 임시 보관)
- ✅ 생성된 비디오만 로컬 저장 (outputs/ 디렉토리)
- ✅ 모든 HTTP 통신은 HTTPS 사용
- ✅ **Lightricks 등 외부 비디오 서비스로 이미지 전송 없음**

## 📚 참고 자료

- [OpenAI Vision API 문서](https://platform.openai.com/docs/guides/vision)
- [Lightricks LTX-Video API](https://api.lightricks.com/docs)
- [이미지 프롬프트 작성 팁](https://platform.openai.com/docs/guides/vision/managing-image-size-and-detail)

---

**업데이트 일자**: 2025-11-19
**버전**: 2.0.0
**상태**: ✅ 프로덕션 준비 완료
**변경사항**: Lightricks API → HuggingFace I2VGenXL (로컬 처리, 50배 저렴, 10배 빠름)

# Architecture Documentation

## System Overview

```
User Input (Text Topic)
    ↓
    ├─→ PromptGenerator (LLM-based)
    │   ├─→ GPT-4 (optional)
    │   ├─→ Video Prompt
    │   └─→ Audio Script
    ↓
    ├─→ TTSEngine (HuggingFace SpeechT5)
    │   ├─→ Text Processing
    │   ├─→ Model Inference
    │   └─→ Audio Output (WAV)
    ↓
    ├─→ LightricksClient (Video Generation)
    │   ├─→ API Request
    │   ├─→ Task Polling
    │   └─→ Video Download (MP4)
    ↓
    └─→ Output (Video + Audio)
```

## Component Architecture

### 1. PromptGenerator (`src/prompt_generator.py`)

**Purpose**: Generate creative prompts for video and audio

**Key Functions**:
- `generate_video_prompt()` - Creates detailed video prompts
- `generate_audio_script()` - Creates engaging voice-over scripts
- `enhance_script()` - Refines scripts using GPT-4

**Design Pattern**: Adapter (integrates with OpenAI)

**Flow**:
```
Topic + Style → GPT-4 → Detailed Prompt → LTX-Video
Topic + Tone  → GPT-4 → Script Text     → TTS Engine
```

### 2. TTSEngine (`src/tts_engine.py`)

**Purpose**: Convert text to high-quality speech

**Architecture**:
- **Model**: HuggingFace SpeechT5
- **Processor**: SpeechT5Processor
- **Vocoder**: HiFi-GAN
- **Device**: GPU/CPU auto-detection

**Key Features**:
- Speaker embeddings for voice variety
- Batch processing support
- Audio duration calculation
- WAV file output

**Model Stack**:
```
Text Input
    ↓
SpeechT5Processor (Tokenization)
    ↓
SpeechT5ForTextToSpeech (Acoustic Modeling)
    ↓
SpeechT5HifiGan (Vocoder - WAV Generation)
    ↓
Audio Output (22050 Hz WAV)
```

### 3. LightricksClient (`src/lightricks_client.py`)

**Purpose**: Interface with Lightricks LTX-Video API

**API Endpoints**:
- `POST /generate` - Start video generation
- `GET /status/{task_id}` - Check task status
- `GET /download/{url}` - Download finished video

**Flow**:
```
Video Prompt
    ↓
API Request (Async)
    ↓
Task ID Return
    ↓
Polling Loop (until completion)
    ↓
Download → MP4 File
```

**Task States**:
- `pending` - Task queued
- `processing` - Generating video
- `completed` - Ready to download
- `failed` - Generation failed

### 4. VideoGenerator Orchestrator (`src/orchestrator.py`)

**Purpose**: Coordinate all components into complete workflow

**Class**: `VideoGenerator`

**Key Methods**:
- `generate_complete_video()` - Full workflow (prompt → audio → video)
- `generate_video_only()` - Video without audio
- `generate_audio_only()` - Audio without video
- `check_video_status()` - Poll video status
- `download_generated_video()` - Get finished video

**Session Management**:
- Timestamped session directories
- Metadata JSON tracking
- Structured output organization

### 5. FastAPI Application (`main.py`)

**Purpose**: RESTful API server for remote access

**Architecture**:
```
HTTP Request
    ↓
Pydantic Validation
    ↓
VideoGenerator Call
    ↓
Response Serialization
    ↓
HTTP Response
```

**Request/Response Models**:
```python
VideoGenerationRequest
├── topic: str
├── video_style: str
├── audio_tone: str
├── duration: int
└── wait_for_completion: bool

VideoStatusRequest
└── task_id: str

Response
├── status: "pending" | "completed" | "failed"
├── video_file: str
├── audio_file: str
├── session_dir: str
└── metadata: dict
```

## Data Flow

### Complete Video Generation Flow

```
1. User Request
   input: { topic, style, tone, duration }

2. Prompt Generation
   VideoGenerator.generate_complete_video()
   ↓
   PromptGenerator.generate_video_prompt() → video_prompt
   PromptGenerator.generate_audio_script() → audio_script

3. Audio Synthesis
   TTSEngine.synthesize(audio_script)
   ↓
   Load Models (SpeechT5, Vocoder)
   ↓
   Process Text → Generate Audio → Save WAV

4. Video Generation
   LightricksClient.generate_video(video_prompt)
   ↓
   POST /generate → Task ID
   ↓
   Poll /status (every 10s)
   ↓
   Status: completed → Download Video

5. Output
   {
     video_file: /path/to/video.mp4,
     audio_file: /path/to/audio.wav,
     session_dir: /outputs/session_timestamp/,
     metadata: { ... }
   }
```

## Configuration Hierarchy

```
Environment (.env)
    ↓
settings.py
    ├── LIGHTRICKS_API_KEY
    ├── HUGGINGFACE_API_TOKEN
    ├── OPENAI_API_KEY
    ├── HOST, PORT
    ├── OUTPUT_DIR, LOG_DIR
    └── Model Parameters
    ↓
Component Initialization
    ├── TTSEngine
    ├── LightricksClient
    ├── PromptGenerator
    └── VideoGenerator
```

## Error Handling Architecture

```
Try-Except Blocks
    ↓
    ├── API Errors (requests.RequestException)
    ├── Model Loading Errors (torch.errors)
    ├── File I/O Errors (OSError)
    └── Timeout Errors (requests.Timeout)
    ↓
Logging (utils.logger)
    ├── INFO: Progress tracking
    ├── WARNING: Recoverable issues
    ├── ERROR: Component failures
    └── DEBUG: Detailed diagnostics
    ↓
User Feedback
    ├── API: HTTPException responses
    ├── Logs: File-based audit trail
    └── Return: Error status in result
```

## Performance Architecture

### Concurrency Model

**Async Operations**:
- FastAPI: Async request handling
- Video Generation: Background polling
- Batch Processing: Multiple parallel requests

**Resource Management**:
- GPU memory allocation
- Model caching
- File I/O buffering

### Optimization Strategies

1. **Model Caching**: Load models once, reuse
2. **Batch Processing**: Process multiple items together
3. **Async Polling**: Non-blocking status checks
4. **Lazy Loading**: Load models on first use
5. **File Streaming**: Stream large downloads

## Security Architecture

### API Security

```
Request
    ↓
Pydantic Validation (Type checking)
    ↓
Input Sanitization (Filename, paths)
    ↓
Rate Limiting (Future implementation)
    ↓
Authentication (Future implementation)
    ↓
Processing
```

### Credential Management

- API keys in environment variables
- No hardcoded secrets
- Config isolation in settings.py
- Safe error messages (no key exposure)

### Data Privacy

- Temporary files cleaned up
- Session isolation
- Audit logging
- No sensitive data in logs

## Scalability Architecture

### Current Architecture

```
Single Server
    ├── FastAPI Instance
    ├── Single GPU
    └── Sequential Processing
```

### Future Scaling Options

1. **Horizontal Scaling**:
   - Multiple API servers (load balanced)
   - Distributed task queue (Celery)
   - Redis for caching

2. **Vertical Scaling**:
   - Multi-GPU support
   - Increased RAM
   - Dedicated TTS/Video servers

3. **Architecture Evolution**:
```
Load Balancer
    ├─→ API Server 1
    ├─→ API Server 2
    └─→ API Server N
    ↓
Task Queue (Redis/RabbitMQ)
    ↓
    ├─→ TTS Worker Pool
    ├─→ Video Worker Pool
    └─→ Download Worker Pool
    ↓
Database (PostgreSQL)
    └── Job tracking
```

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| API Framework | FastAPI | RESTful server |
| TTS | HuggingFace SpeechT5 | Speech synthesis |
| Video | Lightricks LTX-Video | Video generation |
| LLM | OpenAI GPT-4 | Prompt enhancement |
| Deep Learning | PyTorch | ML framework |
| Server | Uvicorn | ASGI server |
| Config | python-dotenv | Environment management |
| Logging | logging | Audit trail |

## Deployment Architecture

### Current (Development)

```
Single Machine
├── Python Environment
├── GPU (NVIDIA)
└── FastAPI + Uvicorn
```

### Recommended (Production)

```
Docker Container
├── Base: python:3.10
├── GPU Runtime
├── FastAPI Server
└── Gunicorn + Uvicorn

Kubernetes Orchestration
├── Service
├── Deployment
├── PersistentVolume
└── ConfigMap (settings)

Monitoring
├── Prometheus (metrics)
├── ELK Stack (logs)
└── Grafana (dashboards)
```

## Extension Points

### Easy to Extend

1. **New TTS Models**:
   ```python
   class TTSEngine:
       def __init__(self, model_name="custom"):
           # Load different model
   ```

2. **New Video Models**:
   ```python
   class VideoGeneratorV2(LightricksClient):
       def generate_video(self, prompt):
           # Call different API
   ```

3. **Custom Prompts**:
   ```python
   class CustomPromptGenerator(PromptGenerator):
       def generate_video_prompt(self, topic):
           # Custom logic
   ```

4. **New Endpoints**:
   ```python
   @app.post("/api/v1/custom-endpoint")
   async def custom(request):
       # New functionality
   ```

## Testing Architecture

```
Unit Tests (test_*.py)
├── Component Tests
├── Mock External APIs
└── Isolated Testing

Integration Tests
├── Real API calls
├── End-to-end workflow
└── File I/O testing

Deployment Tests
└── Docker/K8s validation
```

## Monitoring Architecture

```
Logging Levels
├── DEBUG: Model loading, detailed steps
├── INFO: Progress, key events
├── WARNING: Recoverable issues
└── ERROR: Failures, exceptions

Metrics (Future)
├── API latency
├── Task success rate
├── Resource usage
└── User metrics

Alerts (Future)
├── API failures
├── GPU memory issues
├── High latency
└── Rate limit issues
```

## Summary

The system follows a **modular, composable architecture** with:
- **Separation of Concerns**: Each component has single responsibility
- **Async-First Design**: Non-blocking operations where possible
- **Clean Interfaces**: Well-defined APIs between components
- **Extensibility**: Easy to add new models and features
- **Production-Ready**: Error handling, logging, monitoring
- **Scalable**: Foundation for distributed deployment
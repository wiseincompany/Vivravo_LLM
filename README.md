# Vivravo Lightricks Video Generator

AI-powered short-form video generation with audio synthesis using HuggingFace TTS and Lightricks LTX-Video API.

## Features

- 🎬 **Video Generation**: Create short-form videos using Lightricks LTX-Video API
- 🎙️ **Audio Synthesis**: Generate high-quality speech from text using HuggingFace SpeechT5
- 📝 **Smart Prompting**: AI-powered prompt generation using GPT-4 (optional)
- 🔄 **Orchestration**: Complete workflow automation from text to video
- 🚀 **FastAPI Server**: RESTful API for easy integration
- 📊 **Batch Processing**: Generate multiple videos in parallel
- 📝 **Logging**: Comprehensive logging for debugging and monitoring

## Project Structure

```
vivravo_Lightricks/
├── config/
│   ├── __init__.py
│   └── settings.py          # Configuration management
├── src/
│   ├── __init__.py
│   ├── orchestrator.py      # Main video generation orchestrator
│   ├── tts_engine.py        # Text-to-Speech engine (HuggingFace)
│   ├── lightricks_client.py # Lightricks API client
│   └── prompt_generator.py  # LLM-based prompt generation
├── utils/
│   ├── __init__.py
│   └── logger.py            # Logging configuration
├── examples/
│   ├── usage_example.py     # Direct usage examples
│   └── api_client_example.py # API client examples
├── tests/
│   └── test_*.py            # Unit tests
├── main.py                  # FastAPI application
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variables template
└── README.md               # This file
```

## Installation

### 1. Clone Repository
```bash
cd /Users/jinseongkim/wiseinc_LLM/vivravo_Lightricks
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables
```bash
cp .env.example .env
# Edit .env and add your API keys:
# - LIGHTRICKS_API_KEY
# - HUGGINGFACE_API_TOKEN
# - OPENAI_API_KEY (optional, for enhanced prompts)
```

## Quick Start

### Using the Library Directly

```python
from src import VideoGenerator

# Initialize generator
generator = VideoGenerator()

# Generate complete video with audio
result = generator.generate_complete_video(
    topic="The Future of AI",
    video_style="cinematic",
    audio_tone="professional",
    duration=60,
    wait_for_completion=False
)

print(f"Task ID: {result['lightricks_task_id']}")
print(f"Session Dir: {result['session_dir']}")
```

### Using the FastAPI Server

#### 1. Start the server
```bash
python main.py
```

The server will start at `http://localhost:8000`

#### 2. Generate a video via API
```bash
curl -X POST http://localhost:8000/api/v1/generate-complete \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "The Future of Technology",
    "video_style": "cinematic",
    "audio_tone": "professional",
    "duration": 60,
    "wait_for_completion": false
  }'
```

#### 3. Check video status
```bash
curl -X POST http://localhost:8000/api/v1/video-status \
  -H "Content-Type: application/json" \
  -d '{"task_id": "your_task_id"}'
```

#### 4. Download completed video
```bash
curl -X POST http://localhost:8000/api/v1/download-video \
  -H "Content-Type: application/json" \
  -d '{"task_id": "your_task_id", "output_path": "/path/to/output.mp4"}'
```

## API Endpoints

### Health & Info
- `GET /health` - Health check
- `GET /api/v1/info` - API information

### Video Generation
- `POST /api/v1/generate-complete` - Generate video with audio
- `POST /api/v1/generate-video-only` - Generate video only
- `POST /api/v1/generate-audio` - Generate audio from script

### Video Management
- `POST /api/v1/video-status` - Check video generation status
- `POST /api/v1/download-video` - Download generated video
- `POST /api/v1/batch-generate` - Batch video generation

## Configuration

Edit `.env` file to configure:

```env
# Lightricks API
LIGHTRICKS_API_KEY=your_key
LIGHTRICKS_API_URL=https://api.lightricks.com/v1

# HuggingFace
HUGGINGFACE_API_TOKEN=your_token
HUGGINGFACE_TTS_MODEL=microsoft/speecht5_tts

# OpenAI (optional)
OPENAI_API_KEY=your_key

# Server
HOST=0.0.0.0
PORT=8000
DEBUG=True

# Output
OUTPUT_DIR=./outputs
LOG_DIR=./logs
```

## Usage Examples

### Example 1: Complete Video Generation
```python
from src import VideoGenerator

generator = VideoGenerator()

result = generator.generate_complete_video(
    topic="Sustainable Energy",
    video_style="documentary",
    audio_tone="engaging",
    duration=30,
    wait_for_completion=True  # Wait for completion
)

if result["status"] == "completed":
    print(f"Video: {result['video_file']}")
    print(f"Audio: {result['audio_file']}")
```

### Example 2: Video Only
```python
result = generator.generate_video_only(
    topic="Space Exploration",
    video_style="cinematic",
    wait_for_completion=False  # Async mode
)

print(f"Task ID: {result['task_id']}")
```

### Example 3: Audio Only
```python
result = generator.generate_audio_only(
    script="Welcome to the future of technology..."
)

print(f"Audio: {result['audio_file']}")
print(f"Duration: {result['duration']}s")
```

### Example 4: Check Status & Download
```python
# Check status
status = generator.check_video_status(task_id)
print(f"Status: {status['status']}")

# Download when ready
if status['status'] == 'completed':
    video_path = generator.download_generated_video(task_id)
    print(f"Downloaded: {video_path}")
```

## Running Examples

```bash
# Direct usage examples
python examples/usage_example.py

# API client examples (requires server running)
python examples/api_client_example.py
```

## Advanced Features

### Batch Processing
```python
topics = [
    "AI and Machine Learning",
    "Quantum Computing",
    "Web3 and Blockchain",
    "Biotech Innovation"
]

results = []
for topic in topics:
    result = generator.generate_complete_video(
        topic=topic,
        wait_for_completion=False
    )
    results.append(result)

# Monitor progress
for result in results:
    task_id = result['lightricks_task_id']
    status = generator.check_video_status(task_id)
    print(f"Task {task_id}: {status['status']}")
```

### Custom Prompts
```python
from src import PromptGenerator

prompt_gen = PromptGenerator()

# Generate custom video prompt
video_prompt = prompt_gen.generate_video_prompt(
    topic="Climate Change",
    style="animated",
    duration=45,
    target_audience="educators"
)

# Generate custom audio script
script = prompt_gen.generate_audio_script(
    topic="Climate Change",
    duration=45,
    tone="educational"
)
```

## Monitoring & Logging

Logs are saved to `logs/` directory:
- `logs/vivravo_lightricks.log` - Main application log

Monitor in real-time:
```bash
tail -f logs/vivravo_lightricks.log
```

## Performance Considerations

1. **GPU Memory**: Ensure sufficient GPU memory for TTS model (2GB+)
2. **API Rate Limits**: Respect Lightricks and HuggingFace rate limits
3. **Video Generation Time**: Budget 5-10 minutes per video
4. **Batch Processing**: Use async mode for multiple videos
5. **Caching**: Sessions are cached for faster retrieval

## Troubleshooting

### "LIGHTRICKS_API_KEY is not set"
- Ensure `.env` file exists and contains valid API key
- Verify environment variables are loaded: `python -c "from config import LIGHTRICKS_API_KEY; print(LIGHTRICKS_API_KEY)"`

### TTS Model Load Error
- Check HuggingFace API token: `HUGGINGFACE_API_TOKEN`
- Verify internet connection for model download
- Check disk space for model storage (5GB+)

### Video Generation Timeout
- Increase `max_wait_time` in `generate_and_download()`
- Check Lightricks API status
- Verify network connectivity

### Out of Memory Errors
- Reduce batch size
- Run on machine with more RAM
- Use CPU fallback: set `DEVICE=cpu` in `.env`

## Dependencies

Key dependencies:
- **FastAPI**: Web framework
- **torch**: Deep learning
- **transformers**: HuggingFace models
- **torchaudio**: Audio processing
- **requests**: HTTP client
- **python-dotenv**: Environment management

See `requirements.txt` for complete list.

## API Response Format

### Successful Response
```json
{
  "status": "completed",
  "timestamp": "20240101_120000",
  "topic": "AI and Machine Learning",
  "video_file": "/path/to/video.mp4",
  "audio_file": "/path/to/audio.wav",
  "audio_duration": 45.2,
  "session_dir": "/path/to/session",
  "steps_completed": [
    "video_prompt_generated",
    "audio_script_generated",
    "audio_synthesized",
    "video_generated"
  ]
}
```

### Error Response
```json
{
  "status": "failed",
  "error": "Error message describing what went wrong"
}
```

## Contributing

Contributions welcome! Areas for enhancement:
- Additional TTS models support
- Video post-processing
- Advanced prompt optimization
- Performance improvements
- API authentication
- Database integration for tracking

## License

MIT License - See LICENSE file for details

## Support

For issues and support:
1. Check logs in `logs/` directory
2. Review examples in `examples/` directory
3. Check API documentation at `GET /api/v1/info`
4. Verify environment configuration

## Roadmap

- [ ] Support for multiple video models
- [ ] Advanced video editing and composition
- [ ] Real-time video preview
- [ ] Analytics and performance metrics
- [ ] Database backend for job management
- [ ] Webhook notifications
- [ ] Multi-language support
- [ ] Custom voice profiles
- [ ] Interactive UI dashboard
- [ ] Docker containerization
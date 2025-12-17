# Quick Start Guide

## 5-Minute Setup

### 1. Set Up Environment

```bash
cd /Users/jinseongkim/wiseinc_LLM/vivravo_Lightricks

# Copy environment template
cp .env.example .env
```

### 2. Add Your API Keys

Edit `.env` file and add:
```
LIGHTRICKS_API_KEY=your_lightricks_key_here
HUGGINGFACE_API_TOKEN=your_huggingface_token_here
OPENAI_API_KEY=your_openai_key_here  # Optional
```

### 3. Install Dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4. Run Examples

#### Option A: Direct Usage (No Server)
```bash
python examples/usage_example.py
```

#### Option B: Start API Server
```bash
./run_server.sh
# Server starts at http://localhost:8000
```

## Common Tasks

### Generate Video with Audio
```python
from src import VideoGenerator

gen = VideoGenerator()
result = gen.generate_complete_video(
    topic="AI and Innovation",
    wait_for_completion=False  # Async mode
)
print(result['lightricks_task_id'])
```

### Check Video Status
```python
status = gen.check_video_status(task_id)
print(status['status'])  # pending, processing, completed, failed
```

### Generate Audio Only
```python
result = gen.generate_audio_only(
    script="Your text here..."
)
print(result['audio_file'])
```

### Use API Server
```bash
# Generate video
curl -X POST http://localhost:8000/api/v1/generate-complete \
  -H "Content-Type: application/json" \
  -d '{"topic": "AI Future", "duration": 60}'

# Check status
curl -X POST http://localhost:8000/api/v1/video-status \
  -H "Content-Type: application/json" \
  -d '{"task_id": "YOUR_TASK_ID"}'
```

## Troubleshooting

### Error: "LIGHTRICKS_API_KEY is not set"
→ Check `.env` file exists and has valid key

### Error: "Model download failed"
→ Check internet connection and HuggingFace token

### ImportError
→ Activate venv: `source venv/bin/activate`

## API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Health check |
| `/api/v1/generate-complete` | POST | Video + Audio |
| `/api/v1/generate-video-only` | POST | Video only |
| `/api/v1/generate-audio` | POST | Audio only |
| `/api/v1/video-status` | POST | Check status |
| `/api/v1/download-video` | POST | Download video |

## File Structure

```
vivravo_Lightricks/
├── src/
│   ├── orchestrator.py     # Main engine
│   ├── tts_engine.py       # Speech synthesis
│   ├── lightricks_client.py # Video API
│   └── prompt_generator.py # Prompt creation
├── config/
│   └── settings.py         # Configuration
├── examples/
│   ├── usage_example.py    # Direct usage
│   └── api_client_example.py # API usage
├── main.py                 # FastAPI server
└── requirements.txt        # Dependencies
```

## Output Structure

Generated files are saved to `outputs/session_TIMESTAMP/`:
```
outputs/
└── session_20240101_120000/
    ├── metadata.json    # Session info
    ├── audio.wav        # Generated audio
    ├── video.mp4        # Generated video
    └── logs/           # Session logs
```

## Next Steps

1. Check `README.md` for comprehensive documentation
2. Review examples in `examples/` folder
3. Explore API at `http://localhost:8000/docs` (when server running)
4. Customize prompts and settings in your code
5. Implement batch processing for multiple videos

## Performance Tips

- Use `wait_for_completion=False` for async operations
- Process multiple videos in parallel
- Monitor GPU memory usage
- Keep logs for debugging
- Cache successful prompts

## Additional Resources

- Lightricks API: https://lightricks.com/docs
- HuggingFace: https://huggingface.co
- FastAPI: https://fastapi.tiangolo.com
- Project Repository: `./README.md`
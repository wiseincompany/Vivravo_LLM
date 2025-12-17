#!/bin/bash

# Vivravo Lightricks Server Startup Script

echo "=================================="
echo "Vivravo Lightricks Video Generator"
echo "=================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check if dependencies are installed
echo "Checking dependencies..."
pip install -q -r requirements.txt

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo ""
    echo "⚠️  .env file not found!"
    echo "Please create .env file from .env.example:"
    echo "  cp .env.example .env"
    echo ""
    echo "Then edit .env and add your API keys:"
    echo "  - LIGHTRICKS_API_KEY"
    echo "  - HUGGINGFACE_API_TOKEN"
    echo "  - OPENAI_API_KEY (optional)"
    echo ""
    exit 1
fi

# Start the server
echo ""
echo "Starting server..."
echo "Server will be available at: http://localhost:8000"
echo "API Documentation: http://localhost:8000/docs"
echo ""
python main.py
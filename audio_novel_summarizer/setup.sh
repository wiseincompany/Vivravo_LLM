#!/bin/bash

# 오디오 소설 음성 유지 요약 시스템 설치 스크립트

echo "=================================="
echo "오디오 소설 음성 유지 요약 시스템"
echo "설치 스크립트"
echo "=================================="
echo ""

# 현재 디렉토리 확인
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# 1. 가상 환경 생성
echo "1️⃣  가상 환경 생성 중..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✅ 가상 환경 생성 완료"
else
    echo "⚠️  가상 환경이 이미 존재합니다"
fi

# 2. 가상 환경 활성화
echo ""
echo "2️⃣  가상 환경 활성화 중..."
source venv/bin/activate

# 3. pip 업그레이드
echo ""
echo "3️⃣  pip 업그레이드 중..."
pip install --upgrade pip

# 4. 의존성 설치
echo ""
echo "4️⃣  의존성 설치 중..."
echo "   (시간이 걸릴 수 있습니다...)"
pip install -r requirements.txt

# 5. .env 파일 확인
echo ""
echo "5️⃣  환경 변수 설정 확인 중..."
if [ ! -f ".env" ]; then
    echo "⚠️  .env 파일이 없습니다"
    echo ""
    echo "다음 명령어로 .env 파일을 생성하세요:"
    echo '  echo "OPENAI_API_KEY=your_api_key_here" > .env'
    echo '  echo "DEVICE=cuda" >> .env'
    echo ""
    echo "또는 env_example.txt를 참고하여 .env 파일을 생성하세요"
else
    echo "✅ .env 파일이 존재합니다"
fi

echo ""
echo "=================================="
echo "✅ 설치 완료!"
echo "=================================="
echo ""
echo "사용 방법:"
echo "  source venv/bin/activate"
echo "  python main.py input_audio.wav"
echo ""


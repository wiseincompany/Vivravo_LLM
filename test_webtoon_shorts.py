"""
웹툰 숏츠 생성 테스트 스크립트
테스트 디렉토리의 이미지 파일들을 업로드하여 숏츠 생성 및 오디오 확인
"""

import requests
import os
from pathlib import Path
import json

# 테스트 디렉토리 경로
TEST_DIR = Path("/Users/jinseongkim/Downloads/웹툰 및 자료/테스트/내일이면/")
API_URL = "http://localhost:4040/generate-webtoon-shorts"

def test_webtoon_shorts():
    """웹툰 숏츠 생성 테스트"""
    print("=" * 60)
    print("📚 웹툰 숏츠 생성 테스트 시작")
    print("=" * 60)
    
    # 이미지 파일 목록 가져오기 (정렬)
    image_files = sorted([f for f in TEST_DIR.glob("*.jpg")])
    
    if not image_files:
        print(f"❌ 이미지 파일을 찾을 수 없습니다: {TEST_DIR}")
        return
    
    print(f"📁 찾은 이미지 파일: {len(image_files)}개")
    print(f"   디렉토리: {TEST_DIR}")
    print(f"   파일 목록:")
    for i, img in enumerate(image_files[:5], 1):
        print(f"     {i}. {img.name}")
    if len(image_files) > 5:
        print(f"     ... 외 {len(image_files) - 5}개")
    
    # 최대 20개까지만 사용 (서버 제한)
    image_files = image_files[:20]
    print(f"\n📤 업로드할 이미지: {len(image_files)}개")
    
    # 파일 준비
    files = []
    for img_path in image_files:
        with open(img_path, 'rb') as f:
            files.append(('files', (img_path.name, f.read(), 'image/jpeg')))
    
    print(f"\n🚀 API 호출 중...")
    print(f"   URL: {API_URL}")
    
    try:
        # API 호출
        response = requests.post(
            API_URL,
            files=files,
            timeout=600  # 10분 타임아웃
        )
        
        print(f"\n📊 응답 상태 코드: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n✅ 숏츠 생성 성공!")
            print(f"   상태: {result.get('status')}")
            print(f"   메시지: {result.get('message')}")
            print(f"   처리된 이미지: {result.get('image_count')}개")
            print(f"   비디오 경로: {result.get('video_path')}")
            
            # 스토리 확인
            story = result.get('story', '')
            if story:
                print(f"\n📖 생성된 스토리:")
                print(f"   {story[:200]}..." if len(story) > 200 else f"   {story}")
            
            # 대사 확인
            dialogues = result.get('dialogues', [])
            if dialogues:
                print(f"\n💬 생성된 대사 ({len(dialogues)}개):")
                for i, dialogue in enumerate(dialogues[:5], 1):
                    print(f"   {i}. {dialogue}")
                if len(dialogues) > 5:
                    print(f"   ... 외 {len(dialogues) - 5}개")
            
            # 비디오 파일 확인
            video_path = result.get('video_path')
            if video_path and os.path.exists(video_path):
                file_size = os.path.getsize(video_path) / (1024 * 1024)  # MB
                print(f"\n🎬 비디오 파일:")
                print(f"   경로: {video_path}")
                print(f"   크기: {file_size:.2f} MB")
                
                # 오디오 확인을 위해 ffprobe 사용 (있는 경우)
                import subprocess
                try:
                    cmd = [
                        'ffprobe', '-v', 'error', '-show_entries',
                        'stream=codec_type,codec_name', '-of', 'json',
                        video_path
                    ]
                    probe_result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                    if probe_result.returncode == 0:
                        probe_data = json.loads(probe_result.stdout)
                        streams = probe_data.get('streams', [])
                        audio_streams = [s for s in streams if s.get('codec_type') == 'audio']
                        video_streams = [s for s in streams if s.get('codec_type') == 'video']
                        
                        print(f"   비디오 스트림: {len(video_streams)}개")
                        if video_streams:
                            print(f"     코덱: {video_streams[0].get('codec_name', 'unknown')}")
                        
                        print(f"   오디오 스트림: {len(audio_streams)}개")
                        if audio_streams:
                            print(f"     코덱: {audio_streams[0].get('codec_name', 'unknown')}")
                            print(f"   ✅ 오디오가 포함되어 있습니다!")
                        else:
                            print(f"   ⚠️  오디오 스트림이 없습니다.")
                except FileNotFoundError:
                    print(f"   ℹ️  ffprobe를 사용할 수 없어 오디오 확인을 건너뜁니다.")
                except Exception as e:
                    print(f"   ⚠️  오디오 확인 중 오류: {str(e)}")
            else:
                print(f"\n⚠️  비디오 파일을 찾을 수 없습니다: {video_path}")
        else:
            print(f"\n❌ 오류 발생!")
            print(f"   응답: {response.text}")
            
    except requests.exceptions.Timeout:
        print(f"\n⏱️  요청 타임아웃 (600초 초과)")
    except Exception as e:
        print(f"\n❌ 오류 발생: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_webtoon_shorts()


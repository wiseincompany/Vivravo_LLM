"""
웹툰 숏츠 생성 테스트 (상세 로그 포함)
"""

import requests
import os
from pathlib import Path
import json
import subprocess

# 테스트 디렉토리 경로
TEST_DIR = Path("/Users/jinseongkim/Downloads/웹툰 및 자료/테스트/내일이면/")
API_URL = "http://localhost:4040/generate-webtoon-shorts"

def check_video_audio(video_path):
    """비디오 파일의 오디오 스트림 확인"""
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-show_entries',
            'stream=codec_type,codec_name', '-of', 'json',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            data = json.loads(result.stdout)
            streams = data.get('streams', [])
            audio_streams = [s for s in streams if s.get('codec_type') == 'audio']
            return len(audio_streams) > 0, len(audio_streams)
        return False, 0
    except:
        return False, 0

def test_webtoon_shorts():
    """웹툰 숏츠 생성 테스트"""
    print("=" * 60)
    print("📚 웹툰 숏츠 생성 테스트 (오디오 확인)")
    print("=" * 60)
    
    # 이미지 파일 목록 가져오기 (정렬)
    image_files = sorted([f for f in TEST_DIR.glob("*.jpg")])[:10]  # 10개만 테스트
    
    if not image_files:
        print(f"❌ 이미지 파일을 찾을 수 없습니다: {TEST_DIR}")
        return
    
    print(f"📁 테스트 이미지: {len(image_files)}개")
    
    # 파일 준비
    files = []
    for img_path in image_files:
        with open(img_path, 'rb') as f:
            files.append(('files', (img_path.name, f.read(), 'image/jpeg')))
    
    print(f"\n🚀 API 호출 중...")
    print(f"   URL: {API_URL}")
    print(f"   ⏳ 처리 시간이 오래 걸릴 수 있습니다 (1-2분)...")
    
    try:
        # API 호출
        response = requests.post(
            API_URL,
            files=files,
            timeout=600
        )
        
        print(f"\n📊 응답 상태 코드: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n✅ 숏츠 생성 성공!")
            print(f"   상태: {result.get('status')}")
            print(f"   처리된 이미지: {result.get('image_count')}개")
            
            # 대사 확인
            dialogues = result.get('dialogues', [])
            print(f"\n💬 생성된 대사: {len(dialogues)}개")
            if dialogues:
                for i, dialogue in enumerate(dialogues[:3], 1):
                    print(f"   {i}. {dialogue[:50]}...")
            
            # 비디오 파일 확인
            video_path = result.get('video_path')
            if video_path:
                video_path = Path(video_path)
                if not video_path.is_absolute():
                    video_path = Path("/Users/jinseongkim/wiseinc_LLM/vivravo_Lightricks") / video_path
                
                if video_path.exists():
                    file_size = video_path.stat().st_size / (1024 * 1024)
                    print(f"\n🎬 비디오 파일:")
                    print(f"   경로: {video_path}")
                    print(f"   크기: {file_size:.2f} MB")
                    
                    # 오디오 스트림 확인
                    has_audio, audio_count = check_video_audio(str(video_path))
                    if has_audio:
                        print(f"   ✅ 오디오 스트림: {audio_count}개 (오디오 포함!)")
                    else:
                        print(f"   ⚠️  오디오 스트림 없음 (오디오가 포함되지 않았습니다)")
                        
                        # 최종 비디오 파일 확인
                        final_video = video_path.parent / f"{video_path.stem}_final.mp4"
                        if final_video.exists():
                            print(f"\n   🔍 최종 비디오 파일 발견: {final_video.name}")
                            has_audio_final, audio_count_final = check_video_audio(str(final_video))
                            if has_audio_final:
                                print(f"   ✅ 최종 비디오에 오디오 포함!")
                            else:
                                print(f"   ⚠️  최종 비디오에도 오디오 없음")
                else:
                    print(f"\n⚠️  비디오 파일을 찾을 수 없습니다: {video_path}")
        else:
            print(f"\n❌ 오류 발생!")
            print(f"   응답: {response.text[:500]}")
            
    except requests.exceptions.Timeout:
        print(f"\n⏱️  요청 타임아웃 (600초 초과)")
    except Exception as e:
        print(f"\n❌ 오류 발생: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_webtoon_shorts()


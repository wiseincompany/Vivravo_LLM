from typing import Optional, Dict
import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from config import HUGGINGFACE_API_TOKEN, HUGGINGFACE_SUMMARY_MODEL, DEVICE
from utils.logger import logger


class TextSummarizer:
    """텍스트 요약 서비스 (HuggingFace 모델 사용)"""

    def __init__(self, model_name: str = None):
        """
        요약 서비스 초기화
        
        Args:
            model_name: HuggingFace 모델 이름 (None이면 설정 파일에서 가져옴)
                - gogamza/kobart-base-v2: 한국어 요약 모델 (권장)
                - facebook/bart-large-cnn: 영어 요약 모델
                - paust/pko-t5-large: 한국어 T5 모델
        """
        # 모델 이름 설정
        if model_name:
            self.model_name = model_name
        elif HUGGINGFACE_SUMMARY_MODEL:
            self.model_name = HUGGINGFACE_SUMMARY_MODEL
        else:
            self.model_name = "gogamza/kobart-base-v2"  # 기본값
        
        self.device = DEVICE if torch.cuda.is_available() and DEVICE == "cuda" else "cpu"
        self.tokenizer = None
        self.model = None
        
        try:
            logger.info(f"Loading HuggingFace summarization model: {self.model_name}")
            logger.info(f"Device: {self.device}")
            
            # 토크나이저 로드
            token_kwargs = {}
            if HUGGINGFACE_API_TOKEN:
                token_kwargs["token"] = HUGGINGFACE_API_TOKEN
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                **token_kwargs
            )
            
            # 모델 로드
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                **token_kwargs
            ).to(self.device)
            
            self.model.eval()  # 평가 모드로 설정
            
            logger.info("✓ TextSummarizer initialized successfully with HuggingFace model")
            
        except Exception as e:
            logger.error(f"Failed to initialize TextSummarizer: {str(e)}")
            logger.warning("TextSummarizer will use basic summarization as fallback")
            self.tokenizer = None
            self.model = None

    def _expand_summary(self, summary: str, original_text: str, target_length: int = 300) -> str:
        """요약이 너무 짧을 경우 원문에서 추가 정보를 포함하여 확장"""
        if len(summary) >= target_length * 0.9:
            return summary
        
        # 원문에서 주요 문장 추출
        original_sentences = original_text.split('.')
        original_sentences = [s.strip() for s in original_sentences if s.strip() and len(s.strip()) > 10]
        
        # 요약에 포함되지 않은 문장 찾기
        summary_words = set(summary.split())
        additional_sentences = []
        
        for sentence in original_sentences:
            sentence_words = set(sentence.split())
            # 요약과 겹치는 단어가 적은 문장 우선 선택
            overlap = len(summary_words & sentence_words)
            if overlap < len(sentence_words) * 0.5 and len(sentence) > 20:
                additional_sentences.append(sentence)
        
        # 추가 문장을 요약에 추가
        current_length = len(summary)
        for sentence in additional_sentences[:3]:  # 최대 3개 문장 추가
            if current_length + len(sentence) + 2 <= target_length * 1.1:
                summary += '. ' + sentence
                current_length = len(summary)
            else:
                break
        
        return summary.strip()

    def _remove_repetitions(self, text: str) -> str:
        """텍스트에서 반복된 구문 제거 (강화 버전)"""
        import re
        
        # 0. 이상한 문자 패턴 제거 ("제제 =가가" 같은 것)
        text = re.sub(r'[=＝]\s*[가-힣]+', '', text)  # "=가가" 같은 패턴 제거
        text = re.sub(r'[가-힣]+\s*[=＝]\s*[가-힣]+', lambda m: m.group().split('=')[0] if '=' in m.group() else m.group(), text)
        # "제제 =가가" 같은 패턴 완전 제거
        text = re.sub(r'[가-힣]+\s*[=＝]\s*[가-힣]+\s*', '', text)
        
        # 1. 연속된 구두점 제거
        text = re.sub(r'[,，]{2,}', ',', text)
        text = re.sub(r'[.。]{2,}', '.', text)
        text = re.sub(r'[!！]{2,}', '!', text)
        text = re.sub(r'[?？]{2,}', '?', text)
        
        # 2. 연속된 동일 단어 제거 (완전히 제거, 1개만 남김)
        words = text.split()
        cleaned_words = []
        prev_word = None
        
        for word in words:
            # 단어 정규화 (구두점 제거 후 비교)
            normalized_word = re.sub(r'[^\w가-힣]', '', word.lower())
            prev_normalized = re.sub(r'[^\w가-힣]', '', prev_word.lower()) if prev_word else None
            
            if normalized_word and normalized_word == prev_normalized:
                # 연속된 동일 단어는 건너뛰기
                continue
            else:
                cleaned_words.append(word)
                prev_word = word
        
        result = ' '.join(cleaned_words)
        
        # 3. 의미 없는 반복 패턴 제거 (먼저 처리)
        # "했다.했다.했다" -> "했다." (구두점 포함)
        result = re.sub(r'([가-힣]+다\.)\s*\1+', r'\1', result)
        result = re.sub(r'([가-힣]+었다\.)\s*\1+', r'\1', result)
        result = re.sub(r'([가-힣]+했다\.)\s*\1+', r'\1', result)
        result = re.sub(r'([가-힣]+났다\.)\s*\1+', r'\1', result)
        result = re.sub(r'([가-힣]+았다\.)\s*\1+', r'\1', result)
        result = re.sub(r'([가-힣]+졌다\.)\s*\1+', r'\1', result)
        result = re.sub(r'([가-힣]+했다\.)\s*\1+', r'\1', result)
        
        # "했다했다했다" -> "했다" (구두점 없이 붙어있는 경우)
        result = re.sub(r'([가-힣]+다)(\1)+', r'\1', result)
        result = re.sub(r'([가-힣]+었다)(\1)+', r'\1', result)
        result = re.sub(r'([가-힣]+했다)(\1)+', r'\1', result)
        result = re.sub(r'([가-힣]+났다)(\1)+', r'\1', result)
        result = re.sub(r'([가-힣]+았다)(\1)+', r'\1', result)
        result = re.sub(r'([가-힣]+졌다)(\1)+', r'\1', result)
        
        # "되찾았았았았다" -> "되찾았다" (같은 글자 반복)
        result = re.sub(r'([가-힣])(\1){3,}', r'\1', result)  # 같은 글자가 4번 이상 반복
        
        # "평화를 되찾았다고.평화를 되찾았했다" 같은 패턴 제거
        result = re.sub(r'([가-힣\s]+)\1+', r'\1', result)  # 전체 구문 반복
        
        # 4. 연속된 동일 구문 제거 (문장 단위) - 강화
        # 먼저 구두점 없이 붙어있는 문장 분리 ("평화를 되찾았다고.평화를 되찾았했다")
        result = re.sub(r'([가-힣]+)([.!?。！？])([가-힣])', r'\1\2 \3', result)
        
        # 문장을 구두점으로 분리
        parts = re.split(r'([.!?。！？]\s*)', result)
        cleaned_parts = []
        seen_sentences = []
        max_history = 10  # 최근 10개 문장 추적
        
        i = 0
        while i < len(parts):
            if i < len(parts) - 1:
                sentence = parts[i].strip()
                punct = parts[i + 1] if i + 1 < len(parts) else ''
                
                if sentence and len(sentence) > 2:  # 최소 3자 이상인 문장만
                    # 정규화된 문장 (공백 제거, 소문자, 구두점 제거)
                    normalized = re.sub(r'[^\w가-힣]', '', sentence.lower())
                    
                    # 최근 본 문장들과 비교 (연속 중복 체크)
                    is_duplicate = False
                    if normalized and len(normalized) >= 3:
                        # 최근 5개 문장 중 하나와 80% 이상 유사하면 중복으로 간주
                        for prev_norm in seen_sentences[-5:]:
                            if prev_norm and len(prev_norm) >= 3:
                                # 유사도 계산 (간단한 방법)
                                if normalized == prev_norm:
                                    is_duplicate = True
                                    break
                                # 부분 일치도 체크 (한 문장이 다른 문장에 포함되는 경우)
                                if normalized in prev_norm or prev_norm in normalized:
                                    if abs(len(normalized) - len(prev_norm)) < max(len(normalized), len(prev_norm)) * 0.3:
                                        is_duplicate = True
                                        break
                    
                    if is_duplicate:
                        i += 2
                        continue
                    
                    # 히스토리에 추가
                    seen_sentences.append(normalized)
                    if len(seen_sentences) > max_history:
                        seen_sentences.pop(0)
                    
                    cleaned_parts.append(sentence + punct)
                else:
                    if sentence:
                        cleaned_parts.append(sentence)
                    cleaned_parts.append(punct)
                i += 2
            else:
                if parts[i].strip():
                    cleaned_parts.append(parts[i])
                i += 1
        
        result = ''.join(cleaned_parts)
        
        # 5. 연속된 동일 단어 재확인 (강화)
        words = result.split()
        final_words = []
        prev_word_norm = None
        
        for word in words:
            normalized = re.sub(r'[^\w가-힣]', '', word.lower())
            
            # 연속된 동일 단어는 완전히 제거 (1개만 남김)
            if normalized and normalized == prev_word_norm:
                continue
            
            final_words.append(word)
            prev_word_norm = normalized
        
        result = ' '.join(final_words)
        
        # 5-1. 특정 단어 패턴의 반복 제거 ("함께 함께", "많이 많이" 등)
        common_repeats = ['함께', '많이', '좋아', '행복', '이제', '겨우', '모두', '다시', '그리고', '또']
        for repeat_word in common_repeats:
            pattern = rf'\b{re.escape(repeat_word)}\s+{re.escape(repeat_word)}\b'
            result = re.sub(pattern, repeat_word, result, flags=re.IGNORECASE)
        
        # 5-2. 괄호 안의 중복 제거 ("삼존( 삼존(三尊)") - 최종 강화 버전
        # 여러 패턴으로 반복 시도
        max_iterations = 15
        for iteration in range(max_iterations):
            old_result = result
            
            # 패턴 1: "삼존( 삼존(三尊)" -> "삼존(三尊)" (공백 포함, 다양한 공백 패턴)
            result = re.sub(r'([가-힣]+)\s*\(\s*\1\s*\(([^)]+)\)', r'\1(\2)', result)
            # 패턴 2: "삼존( 삼존(" -> "삼존("
            result = re.sub(r'([가-힣]+)\s*\(\s*\1\s*\(', r'\1(', result)
            # 패턴 3: "삼존( 삼존(三尊)이라" -> "삼존(三尊)이라" (뒤에 한글)
            result = re.sub(r'([가-힣]+)\s+\(\s+\1\s+\(([^)]+)\)\s*([가-힣])', r'\1(\2)\3', result)
            # 패턴 4: "삼존( 삼존(三尊)" -> "삼존(三尊)" (끝)
            result = re.sub(r'([가-힣]+)\s+\(\s+\1\s+\(([^)]+)\)', r'\1(\2)', result)
            # 패턴 5: 중복된 괄호 패턴 제거
            result = re.sub(r'\(([^)]+)\)\s*\(\1\)', r'(\1)', result)
            # 패턴 6: "단어(단어(내용)" 패턴 (공백 없이)
            result = re.sub(r'([가-힣]+)\(\1\(([^)]+)\)', r'\1(\2)', result)
            
            if result == old_result:
                break
        
        # 추가: 직접 문자열 순회로 확실하게 처리
        # "삼존( 삼존(三尊)이라" 같은 패턴을 찾아서 처리
        # 더 포괄적인 패턴 사용
        pattern = re.compile(r'([가-힣]+)\s+\(\s+\1\s+\(([^)]+)\)')
        matches = list(pattern.finditer(result))
        if matches:
            # 뒤에서부터 처리 (인덱스 변경 방지)
            for match in reversed(matches):
                word = match.group(1)
                content = match.group(2)
                replacement = f'{word}({content})'
                result = result[:match.start()] + replacement + result[match.end():]
        
        # 최종 확인: "단어( 단어(" 패턴이 남아있는지 체크하고 제거
        while True:
            old_result = result
            # "단어( 단어(내용)다른글자" 모든 변형 처리
            result = re.sub(r'([가-힣]+)\s+\(\s+\1\s+\(([^)]+)\)([가-힣\s]*)', r'\1(\2)\3', result)
            if result == old_result:
                break
        
        # 최종 직접 처리: "단어( 단어(내용)" 패턴을 정확히 찾기
        # 모든 한글 단어에 대해 중복 괄호 패턴 제거 (최우선 처리)
        words_in_text = re.findall(r'[가-힣]{2,}', result)  # 2자 이상의 한글 단어
        unique_words = sorted(set(words_in_text), key=len, reverse=True)  # 긴 단어부터 처리
        
        for word in unique_words:
            if len(word) >= 2:
                # 패턴 1: "단어( 공백 단어(내용)" (두 번째 단어 뒤 공백 없음, 뒤에 아무것도 없거나 공백)
                pattern1 = re.escape(word) + r'\(\s+' + re.escape(word) + r'\(([^)]+)\)(?![가-힣])'
                result = re.sub(pattern1, word + r'(\1)', result)
                # 패턴 2: "단어( 공백 단어(내용)다른글자" (뒤에 한글)
                pattern2 = re.escape(word) + r'\(\s+' + re.escape(word) + r'\(([^)]+)\)([가-힣])'
                result = re.sub(pattern2, word + r'(\1)\2', result)
                # 패턴 3: "단어( 공백 단어(내용) 공백" (뒤에 공백)
                pattern3 = re.escape(word) + r'\(\s+' + re.escape(word) + r'\(([^)]+)\)\s+'
                result = re.sub(pattern3, word + r'(\1) ', result)
        
        # 6. 연속된 공백 정리
        result = re.sub(r'\s+', ' ', result)
        
        # 7. 연속된 점이나 쉼표 정리
        result = re.sub(r'\.\s*\.+', '.', result)
        result = re.sub(r',\s*,+', ',', result)
        result = re.sub(r'\.\s*\.', '.', result)
        
        # 8. "헉", "그런데" 같은 불필요한 반복 제거
        result = re.sub(r'(헉\s*)+', '', result)
        result = re.sub(r'(그런데\s*){2,}', '그런데 ', result)
        result = re.sub(r'(이제\s*){2,}', '이제 ', result)
        result = re.sub(r'(겨우\s*){2,}', '겨우 ', result)
        
        # 9. 마지막 정리: 연속된 공백과 구두점
        result = re.sub(r'\s+', ' ', result)
        result = re.sub(r'\s*([.!?。！？])\s*\1+', r'\1', result)
        
        # 10. 최종 중복 문장 제거 (전체 텍스트에서) - 강화
        # 구두점으로 문장 분리
        sentences = re.split(r'([.!?。！？]\s*)', result)
        final_sentences = []
        seen = set()
        
        i = 0
        while i < len(sentences):
            if i < len(sentences) - 1:
                sent = sentences[i].strip()
                punct = sentences[i + 1] if i + 1 < len(sentences) else ''
                
                if sent and len(sent) > 2:
                    # 정규화: 공백 제거, 소문자, 특수문자 제거
                    norm = re.sub(r'[^\w가-힣]', '', sent.lower())
                    # 의미 있는 문장만 (최소 3자)
                    if len(norm) >= 3:
                        # 완전 일치 체크
                        if norm not in seen:
                            # 부분 일치 및 유사도 체크
                            is_duplicate = False
                            for existing_norm in list(seen):
                                # 완전 일치
                                if norm == existing_norm:
                                    is_duplicate = True
                                    break
                                # 한 문장이 다른 문장의 일부인 경우
                                if len(existing_norm) > len(norm) and norm in existing_norm:
                                    is_duplicate = True
                                    break
                                elif len(norm) > len(existing_norm) and existing_norm in norm:
                                    # 기존 문장이 새 문장의 일부면 기존 것 제거하고 새 것 추가
                                    seen.discard(existing_norm)
                                    # 기존 문장도 final_sentences에서 제거
                                    for idx, fs in enumerate(final_sentences):
                                        fs_norm = re.sub(r'[^\w가-힣]', '', fs.lower())
                                        if fs_norm == existing_norm:
                                            final_sentences.pop(idx)
                                            break
                                    break
                                # 유사도 체크 (공통 단어가 70% 이상)
                                if len(norm) >= 5 and len(existing_norm) >= 5:
                                    common_chars = set(norm) & set(existing_norm)
                                    similarity = len(common_chars) / max(len(set(norm)), len(set(existing_norm)))
                                    if similarity > 0.7:
                                        is_duplicate = True
                                        break
                                # 특정 키워드가 많이 겹치는 경우 (예: "평화를 되찾았다" vs "평화를 회복했다")
                                key_phrases = ['평화', '되찾', '회복', '안정', '이제', '겨우']
                                norm_keywords = [kw for kw in key_phrases if kw in norm]
                                existing_keywords = [kw for kw in key_phrases if kw in existing_norm]
                                if len(norm_keywords) >= 2 and len(existing_keywords) >= 2:
                                    if len(set(norm_keywords) & set(existing_keywords)) >= 2:
                                        # 같은 키워드가 2개 이상 겹치면 유사 문장으로 간주
                                        if abs(len(norm) - len(existing_norm)) < max(len(norm), len(existing_norm)) * 0.5:
                                            is_duplicate = True
                                            break
                            
                            if not is_duplicate:
                                seen.add(norm)
                                final_sentences.append(sent + punct)
                i += 2
            else:
                if sentences[i].strip():
                    final_sentences.append(sentences[i])
                i += 1
        
        result = ''.join(final_sentences)
        
        # 11. 최종 공백 정리
        result = re.sub(r'\s+', ' ', result).strip()
        
        # 12. 최종 괄호 중복 제거 (한 번 더 확실하게)
        # "삼존( 삼존(三尊)이라" 같은 패턴을 직접 찾아서 처리
        words_final = re.findall(r'[가-힣]{2,}', result)
        unique_words_final = sorted(set(words_final), key=len, reverse=True)
        
        for word in unique_words_final:
            if len(word) >= 2:
                # 패턴: "단어( 공백 단어(내용)다른글자"
                pattern = re.escape(word) + r'\(\s+' + re.escape(word) + r'\(([^)]+)\)'
                if re.search(pattern, result):
                    result = re.sub(pattern, word + r'(\1)', result)
        
        return result

    def _calculate_tts_length(self, target_seconds: int = 60) -> tuple:
        """
        TTS 재생 시간에 맞는 토큰 길이 계산
        
        Args:
            target_seconds: 목표 재생 시간 (초)
        
        Returns:
            tuple: (max_length, min_length) 토큰 수
        """
        # 한국어 TTS 기준: 초당 약 2.5-3 단어
        # 한국어는 단어당 평균 1-2 토큰
        words_per_second = 2.8  # 약간 여유있게 2.8 단어/초
        tokens_per_word = 1.3   # 한국어는 단어당 평균 1.3 토큰
        
        target_words = int(target_seconds * words_per_second)
        target_tokens = int(target_words * tokens_per_word)
        
        # 최대 길이: 목표 토큰 수 (약간 여유있게)
        max_length = int(target_tokens * 1.1)
        # 최소 길이: 목표의 80% 정도
        min_length = int(target_tokens * 0.8)
        
        return max_length, min_length

    def summarize(
        self,
        text: str,
        max_length: Optional[int] = None,
        min_length: Optional[int] = None,
        style: str = "concise",
        for_tts: bool = False,
        target_duration: Optional[int] = 60
    ) -> Dict:
        """
        텍스트를 요약합니다.

        Args:
            text: 요약할 텍스트
            max_length: 최대 요약 길이 (토큰 수)
            min_length: 최소 요약 길이 (토큰 수)
            style: 요약 스타일 (concise, detailed) - HuggingFace 모델에서는 제한적 지원
            for_tts: TTS용 요약 여부 (True면 target_duration에 맞춰 자동 조정)
            target_duration: TTS 목표 재생 시간 (초, 기본값: 60초 = 1분)

        Returns:
            dict: 요약 결과
        """
        if not text or not text.strip():
            return {
                "status": "error",
                "error": "입력 텍스트가 비어있습니다."
            }

        # TTS용 요약인 경우 길이 자동 계산
        if for_tts:
            calculated_max, calculated_min = self._calculate_tts_length(target_duration)
            if max_length is None:
                max_length = calculated_max
            if min_length is None:
                min_length = calculated_min
            logger.info(f"TTS용 요약: 목표 {target_duration}초, 토큰 길이 {min_length}-{max_length}")

        try:
            if self.model and self.tokenizer:
                return self._summarize_with_hf(text, max_length, min_length, style, for_tts, target_duration)
            else:
                return self._summarize_basic(text, max_length, for_tts, target_duration)
        except Exception as e:
            logger.error(f"Error summarizing text: {str(e)}")
            # 오류 발생 시 기본 요약으로 폴백
            try:
                return self._summarize_basic(text, max_length)
            except Exception as fallback_error:
                return {
                    "status": "error",
                    "error": str(e)
                }

    def _summarize_with_hf(
        self,
        text: str,
        max_length: Optional[int],
        min_length: Optional[int],
        style: str,
        for_tts: bool = False,
        target_duration: Optional[int] = 60
    ) -> Dict:
        """HuggingFace 모델을 사용한 요약"""
        try:
            logger.info(f"Summarizing text with HuggingFace model (length: {len(text)})")

            # 기본 길이 설정 (300자 내외 목표)
            if max_length is None:
                # 300자 내외로 설정
                # 한국어 기준: 1자 ≈ 0.6-0.7 토큰
                # 300자 목표면 여유있게 350-400 토큰으로 설정
                target_chars = 300
                max_length = int(target_chars * 1.2)  # 약 360 토큰 (여유있게)
                # 원문이 짧으면 원문 길이의 80%로 제한
                input_length = len(text.split())
                if input_length < 100:
                    max_length = max(50, min(max_length, int(input_length * 0.8)))
            
            if min_length is None:
                # 최소 길이는 최대 길이의 75% (약 270 토큰 = 약 200자)
                min_length = int(max_length * 0.75)

            # 스타일에 따라 길이 조정 (300자 목표 유지)
            if style == "detailed":
                # detailed는 조금 더 길게 (약 350자)
                max_length = int(max_length * 1.2)
                min_length = int(min_length * 1.1)
            elif style == "concise":
                # concise는 조금 더 짧게 (약 250자)
                max_length = int(max_length * 0.9)
                min_length = int(min_length * 0.85)

            # 긴 텍스트는 섹션으로 나누어 요약
            if len(text) > 3000:
                logger.info(f"Long text detected ({len(text)} chars), splitting into sections for better summarization")
                summary = self._summarize_long_text(text, max_length, min_length, style, for_tts, target_duration)
                if summary:
                    summary = self._remove_repetitions(summary)
                    # 통계 정보
                    original_length = len(text)
                    summary_length = len(summary)
                    compression_ratio = round((1 - summary_length / original_length) * 100, 2) if original_length > 0 else 0
                    logger.info(f"Text summarized successfully (compression: {compression_ratio}%)")
                    
                    result = {
                        "status": "success",
                        "summary": summary,
                        "original_length": original_length,
                        "summary_length": summary_length,
                        "compression_ratio": compression_ratio,
                        "style": style,
                        "model": self.model_name
                    }
                    
                    if for_tts:
                        word_count = len(summary.split())
                        estimated_duration = word_count / 2.5
                        result["estimated_tts_duration"] = round(estimated_duration, 2)
                        result["target_duration"] = target_duration
                    
                    result["summary_char_count"] = len(summary)
                    result["target_char_count"] = 300
                    return result
            
            # 텍스트를 토큰화
            inputs = self.tokenizer(
                text,
                max_length=512,  # 모델의 최대 입력 길이
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            # 요약 생성
            with torch.no_grad():
                # TTS용 요약인 경우 파라미터 조정
                if for_tts:
                    generate_kwargs = {
                        "max_length": max_length,
                        "min_length": min_length,
                        "num_beams": 6,  # 빔 서치 증가
                        "length_penalty": 1.2,  # 길이 페널티 낮춤 (더 긴 요약)
                        "early_stopping": True,
                        "no_repeat_ngram_size": 5,  # 반복 방지 강화
                        "do_sample": True,  # 샘플링 활성화
                        "temperature": 0.7,  # 온도 설정
                        "top_p": 0.9,  # nucleus sampling
                        "repetition_penalty": 1.5  # 반복 페널티 강화
                    }
                else:
                    # 일반 요약 (300자 목표)
                    # 긴 텍스트는 더 짧게 요약하도록
                    if len(text) > 5000:
                        max_length = min(max_length, 150)  # 최대 150 토큰
                        min_length = min(min_length, 80)   # 최소 80 토큰
                    
                    generate_kwargs = {
                        "max_length": max_length,
                        "min_length": min_length,
                        "num_beams": 8,  # 빔 서치 증가
                        "length_penalty": 1.2,  # 길이 페널티 증가 (짧은 요약 유도)
                        "early_stopping": True,  # 조기 중단 활성화
                        "no_repeat_ngram_size": 5,  # 반복 방지 강화
                        "do_sample": False,  # 샘플링 비활성화
                        "repetition_penalty": 2.0  # 반복 페널티 강화
                    }
                
                summary_ids = self.model.generate(
                    inputs["input_ids"],
                    **generate_kwargs
                )

            # 토큰을 텍스트로 디코딩
            summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            
            # 반복 제거 후처리 (항상 적용)
            summary = self._remove_repetitions(summary)
            
            # 300자 목표에 맞게 길이 조정 (후처리)
            if not for_tts and len(summary) < 250:
                # 너무 짧으면 원문에서 추가 정보 추출 시도
                logger.warning(f"Summary too short ({len(summary)} chars), target: 300 chars")
                summary = self._expand_summary(summary, text, target_length=300)

            # 통계 정보
            original_length = len(text)
            summary_length = len(summary)
            compression_ratio = round((1 - summary_length / original_length) * 100, 2) if original_length > 0 else 0

            logger.info(f"Text summarized successfully (compression: {compression_ratio}%)")

            result = {
                "status": "success",
                "summary": summary,
                "original_length": original_length,
                "summary_length": summary_length,
                "compression_ratio": compression_ratio,
                "style": style,
                "model": self.model_name
            }
            
            # TTS용 요약인 경우 예상 재생 시간 추가
            if for_tts:
                # 한국어 기준: 초당 약 2.5 단어
                word_count = len(summary.split())
                estimated_duration = word_count / 2.5
                result["estimated_tts_duration"] = round(estimated_duration, 2)
                result["target_duration"] = target_duration
            
            # 요약 길이 정보 추가 (문자 수)
            result["summary_char_count"] = len(summary)
            result["target_char_count"] = 300  # 목표 문자 수
            
            return result

        except Exception as e:
            logger.error(f"Error in HuggingFace summarization: {str(e)}")
            raise

    def _summarize_basic(self, text: str, max_length: Optional[int], for_tts: bool = False, target_duration: Optional[int] = 60) -> Dict:
        """기본 요약 (모델 없이)"""
        try:
            # 간단한 문장 분리 및 요약
            sentences = text.split('.')
            sentences = [s.strip() for s in sentences if s.strip()]

            if not sentences:
                return {
                    "status": "error",
                    "error": "요약할 내용이 없습니다."
                }

            # 처음과 마지막 문장을 포함한 간단한 요약
            if len(sentences) <= 3:
                summary = '. '.join(sentences) + '.'
            else:
                summary = '. '.join([sentences[0], sentences[-1]]) + '.'

            # 길이 제한
            if max_length:
                words = summary.split()
                if len(words) > max_length:
                    summary = ' '.join(words[:max_length]) + '...'

            original_length = len(text)
            summary_length = len(summary)
            compression_ratio = round((1 - summary_length / original_length) * 100, 2) if original_length > 0 else 0

            logger.info(f"Basic summarization completed (compression: {compression_ratio}%)")

            result = {
                "status": "success",
                "summary": summary,
                "original_length": original_length,
                "summary_length": summary_length,
                "compression_ratio": compression_ratio,
                "style": "basic",
                "model": "basic"
            }
            
            # TTS용 요약인 경우 예상 재생 시간 추가
            if for_tts:
                word_count = len(summary.split())
                estimated_duration = word_count / 2.5
                result["estimated_tts_duration"] = round(estimated_duration, 2)
                result["target_duration"] = target_duration
            
            # 요약 길이 정보 추가 (문자 수)
            result["summary_char_count"] = len(summary)
            result["target_char_count"] = 300  # 목표 문자 수
            
            return result

        except Exception as e:
            logger.error(f"Error in basic summarization: {str(e)}")
            raise

    def _summarize_long_text(
        self,
        text: str,
        max_length: Optional[int],
        min_length: Optional[int],
        style: str,
        for_tts: bool,
        target_duration: Optional[int]
    ) -> str:
        """긴 텍스트를 섹션으로 나누어 요약"""
        try:
            # 텍스트를 문단으로 분리
            paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
            
            # 섹션 구분자 찾기 (예: "01.", "02.", "EP.", "Chapter" 등)
            sections = []
            current_section = []
            
            for para in paragraphs:
                # 섹션 시작 패턴 확인
                if re.match(r'^\d+[\.\s]|^EP\.|^Chapter|^[가-힣]+장', para):
                    if current_section:
                        sections.append('\n'.join(current_section))
                    current_section = [para]
                else:
                    current_section.append(para)
            
            if current_section:
                sections.append('\n'.join(current_section))
            
            # 섹션이 없거나 너무 많으면 문단 단위로 나누기
            if len(sections) == 0 or len(sections) > 20:
                # 문단을 그룹으로 묶기 (각 그룹은 약 2000자)
                sections = []
                current_section = []
                current_length = 0
                
                for para in paragraphs:
                    para_length = len(para)
                    if current_length + para_length > 2000 and current_section:
                        sections.append('\n'.join(current_section))
                        current_section = [para]
                        current_length = para_length
                    else:
                        current_section.append(para)
                        current_length += para_length
                
                if current_section:
                    sections.append('\n'.join(current_section))
            
            logger.info(f"Text split into {len(sections)} sections")
            
            # 각 섹션에서 핵심 문장 추출 (요약 대신)
            section_summaries = []
            for i, section in enumerate(sections):
                if len(section.strip()) < 50:  # 너무 짧은 섹션은 건너뛰기
                    continue
                
                try:
                    # 섹션에서 핵심 문장 추출
                    sentences = re.split(r'[.!?。！？]\s+', section)
                    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 15]
                    
                    if not sentences:
                        continue
                    
                    # 각 섹션에서 1-2개의 핵심 문장 선택
                    # 1. 첫 문장 (시작)
                    # 2. 중간 또는 끝 부분의 긴 문장 (핵심 내용)
                    key_sentences = []
                    if sentences:
                        key_sentences.append(sentences[0])
                    
                    # 중간 또는 끝 부분에서 의미 있는 문장 찾기
                    if len(sentences) > 2:
                        # 중간 부분 (1/3 지점)
                        mid_idx = len(sentences) // 3
                        if mid_idx < len(sentences):
                            mid_sent = sentences[mid_idx]
                            if len(mid_sent) > 30:
                                key_sentences.append(mid_sent)
                    
                    # 마지막 문장 (결말)
                    if len(sentences) > 1 and sentences[-1] not in key_sentences:
                        if len(sentences[-1]) > 20:
                            key_sentences.append(sentences[-1])
                    
                    # 중복 제거 및 결합
                    unique_sentences = []
                    seen = set()
                    for sent in key_sentences:
                        sent_norm = re.sub(r'[^\w가-힣]', '', sent.lower())
                        if sent_norm not in seen and len(sent_norm) > 5:
                            seen.add(sent_norm)
                            unique_sentences.append(sent)
                    
                    if unique_sentences:
                        section_summary = '. '.join(unique_sentences[:2]) + '.'
                        section_summaries.append(section_summary)
                        
                except Exception as e:
                    logger.warning(f"Error processing section {i+1}: {str(e)}")
                    # 오류 시 섹션의 첫 문장만 사용
                    sentences = section.split('.')
                    if sentences:
                        first_sent = sentences[0].strip()
                        if len(first_sent) > 20:
                            section_summaries.append(first_sent + '.')
            
            # 섹션 요약들을 결합
            if section_summaries:
                combined_summary = ' '.join(section_summaries)
                
                # 최종 요약 길이 조정 (너무 길면 다시 요약)
                if len(combined_summary) > 500:
                    # 최종 요약을 한 번 더 요약
                    final_inputs = self.tokenizer(
                        combined_summary,
                        max_length=512,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt"
                    ).to(self.device)
                    
                    with torch.no_grad():
                        final_summary_ids = self.model.generate(
                            final_inputs["input_ids"],
                            max_length=max_length or 150,
                            min_length=min_length or 80,
                            num_beams=6,
                            length_penalty=1.3,
                            early_stopping=True,
                            no_repeat_ngram_size=4,
                            repetition_penalty=2.0
                        )
                    
                    combined_summary = self.tokenizer.decode(final_summary_ids[0], skip_special_tokens=True)
                    combined_summary = self._remove_repetitions(combined_summary)
                
                return combined_summary
            else:
                # 섹션 요약 실패 시 원문의 핵심 부분만 추출
                sentences = text.split('.')
                key_sentences = []
                for sent in sentences:
                    sent = sent.strip()
                    if len(sent) > 30 and len(key_sentences) < 10:
                        key_sentences.append(sent)
                
                if key_sentences:
                    return '. '.join(key_sentences[:5]) + '.'
                else:
                    return text[:300]  # 최후의 수단
                    
        except Exception as e:
            logger.error(f"Error in long text summarization: {str(e)}")
            # 오류 발생 시 원문의 처음과 끝 부분만 추출
            sentences = text.split('.')
            if len(sentences) > 4:
                return '. '.join([sentences[0], sentences[-1]]) + '.'
            else:
                return text[:300]

    def summarize_batch(self, texts: list, max_length: Optional[int] = None) -> list:
        """
        여러 텍스트를 배치로 요약

        Args:
            texts: 요약할 텍스트 리스트
            max_length: 최대 요약 길이

        Returns:
            list: 요약 결과 리스트
        """
        results = []
        for idx, text in enumerate(texts):
            try:
                result = self.summarize(text, max_length=max_length)
                result["index"] = idx
                results.append(result)
            except Exception as e:
                results.append({
                    "status": "error",
                    "index": idx,
                    "error": str(e)
                })

        logger.info(f"Batch summarization completed: {len(results)} texts processed")
        return results

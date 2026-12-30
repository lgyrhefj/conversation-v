# Real-Time Bilingual AI Speaking Partner (Korean - English)

16GB RAM Windows 로컬 환경에서 실시간 음성 대화를 통해 회화 실력을 키울 수 있도록 설계된 한·영 양방향 AI 회화 파트너입니다.

## 주요 기능
- **한·영 양방향 회화 모드**: 한국어 -> 영어 회화, 영어 -> 한국어 회화 전환 지원
- **스마트 대화 유형 분류 (general / tip)**: 자연스러운 발화에는 대화를 바로 이어가고, 문법이나 시제 오류가 감지될 때만 모국어로 가벼운 뉘앙스 팁을 제공
- **핸즈프리 자동 음성 감지 (VAD)**: 대화 시작하기 클릭 후 종료 전까지 발화 시작과 침묵을 자동 감지하여 연속 대화 진행
- **자연스러운 음성 출력 후처리**: 회화형 신경망 성우(JiMinNeural, AvaNeural)와 호흡 패딩(0.25s), 고음 완화 및 룸 톤 필터(humanize_audio) 적용
- **대화 요약 메모리**: 시스템 프롬프트를 보존하면서 오래된 대화만 백그라운드에서 요약해 문맥 유지

## 사용 모델 및 기술 스택
- **언어 / UI**: Python 3.11, Gradio (실시간 오디오 스트리밍)
- **음성 감지 (VAD)**: RMS 에너지 기반 침묵 감지 + Pre-roll 링 버퍼
- **음성 인식 (STT)**: Faster-Whisper Base (Systran/faster-whisper-base, INT8 양자화, beam_size=1)
- **언어 모델 (LLM)**: Qwen 2.5 7B Instruct (qwen2.5:7b, JSON 구조화 출력)
- **음성 합성 (TTS)**: Microsoft Edge Neural TTS (ko-KR-JiMinNeural, en-US-AvaNeural)
- **오디오 신호 처리**: PyAV (av), NumPy

## 실행 방법
1. Python 3.11 가상환경 생성 및 활성화:
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1

2. 필수 패키지 설치 및 모델 준비:
    pip install -r requirements.txt
    ollama pull qwen2.5:7b

3. 실시간 회화 앱 실행 및 파이프라인 자동 검증:
    python app.py
    python test_pipeline.py

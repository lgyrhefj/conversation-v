import asyncio
import io
import json
import re
import av
import numpy as np
import ollama
import edge_tts
import gradio as gr
from faster_whisper import WhisperModel

MODEL_NAME = "qwen2.5:7b"

LANGUAGES = {
    "한국어 (Korean)": {"code": "ko", "name": "Korean", "voice": "ko-KR-JiMinNeural", "student_voice": "ko-KR-InJoonNeural"},
    "영어 (English)": {"code": "en", "name": "English", "voice": "en-US-AvaNeural", "student_voice": "en-US-GuyNeural"},
}

LANG_BY_CODE = {v["code"]: v for v in LANGUAGES.values()}

DIRECTIONS = {
    "한국어 → 영어 회화 (Korean → English)": ("ko", "en"),
    "영어 → 한국어 회화 (English → Korean)": ("en", "ko"),
}

def build_tutor_system_prompt(user_lang_name: str, learn_lang_name: str) -> dict:
    return {
        "role": "system",
        "content": (
            f"You are a friendly bilingual conversation partner fluent ONLY in {user_lang_name} and {learn_lang_name}.\n"
            "CRITICAL: Never use Chinese characters or any third language.\n"
            f"Classify the user's {learn_lang_name} utterance into one of two conversation types and respond strictly in JSON:\n"
            "1. \"type\": Choose \"tip\" ONLY if the user made a noticeable grammar mistake (e.g., wrong verb tense like 'Yesterday I go', uninflected verb endings like '가다/만나다', or unnatural phrasing); choose \"general\" if the user's sentence is already natural and grammatically fine.\n"
            f"2. \"tip\": Required ONLY when \"type\" is \"tip\". Write ONE brief, friendly sentence in {user_lang_name} that quotes the corrected {learn_lang_name} expression and briefly explains why/what it means. When \"type\" is \"general\", set this to \"\".\n"
            f"3. \"reply\": Always required. Write 1 short natural reaction and 1 casual follow-up question in 100% pure {learn_lang_name}.\n"
            "Output valid JSON only with keys: \"type\", \"tip\", \"reply\"."
        ),
    }

def clean_for_tts(text: str) -> str:
    cleaned = re.sub(r"[*#_~`<>|\[\]\(\)\{\}@\$%\^&\+=\\\/]", "", text)
    cleaned = re.sub(r"[\U00010000-\U0010ffff\u4e00-\u9fff]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()

def has_speakable_content(text: str) -> bool:
    return bool(re.search(r"[가-힣a-zA-Z0-9]", text))

def sanitize_by_language(text: str, lang_code: str, is_tip: bool = False) -> str:
    if lang_code == "ko" and not is_tip:
        text = re.sub(r"[a-zA-Z\u3040-\u30ff\u4e00-\u9fff]+", "", text)
    elif lang_code == "en" and not is_tip:
        text = re.sub(r"[가-힣\u3040-\u30ff\u4e00-\u9fff]+", "", text)
    return re.sub(r"\s+", " ", text).strip()

def resolve_voice_for_text(text: str, expected_lang_code: str) -> tuple[str, str]:
    if re.search(r"[가-힣]", text) and expected_lang_code != "ko":
        return LANG_BY_CODE["ko"]["voice"], "ko"
    if not re.search(r"[가-힣]", text) and expected_lang_code != "en":
        return LANG_BY_CODE["en"]["voice"], "en"
    return LANG_BY_CODE[expected_lang_code]["voice"], expected_lang_code

def parse_tutor_response(raw_text: str, user_code: str, learn_code: str) -> tuple[str, list[tuple[str, str, str, str]]]:
    conv_type = "general"
    tip_text = ""
    reply_text = ""

    try:
        data = json.loads(raw_text)
        conv_type = str(data.get("type", "general")).strip().lower()
        tip_text = str(data.get("tip", "")).strip()
        reply_text = str(data.get("reply", "")).strip()
    except Exception:
        reply_text = raw_text

    segments_info = []
    display_lines = []

    if conv_type == "tip" and tip_text:
        tip_cleaned = sanitize_by_language(clean_for_tts(tip_text), user_code, is_tip=True)
        if has_speakable_content(tip_cleaned):
            voice, actual_lang = resolve_voice_for_text(tip_cleaned, user_code)
            segments_info.append(("[TIP]", tip_cleaned, voice, actual_lang))
            display_lines.append(tip_cleaned)

    if reply_text:
        reply_cleaned = sanitize_by_language(clean_for_tts(reply_text), learn_code, is_tip=False)
        if has_speakable_content(reply_cleaned):
            voice, actual_lang = resolve_voice_for_text(reply_cleaned, learn_code)
            segments_info.append(("[LEARN]", reply_cleaned, voice, actual_lang))
            display_lines.append(reply_cleaned)

    return " ".join(display_lines).strip(), segments_info

def decode_mp3_to_pcm(mp3_bytes: io.BytesIO, target_sr: int = 24000) -> np.ndarray:
    mp3_bytes.seek(0)
    if mp3_bytes.getbuffer().nbytes == 0:
        return np.array([], dtype=np.int16)
    container = av.open(mp3_bytes, format="mp3")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=target_sr)
    chunks = []
    for frame in container.decode(audio=0):
        for r_frame in resampler.resample(frame):
            chunks.append(r_frame.to_ndarray().flatten())
    container.close()
    return np.concatenate(chunks) if chunks else np.array([], dtype=np.int16)

async def synthesize_segment(text: str, voice_id: str, target_sr: int = 24000) -> np.ndarray:
    safe_text = clean_for_tts(text)
    if not has_speakable_content(safe_text):
        return np.array([], dtype=np.int16)
    try:
        communicate = edge_tts.Communicate(safe_text, voice=voice_id, rate="+0%")
        mp3_bytes = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_bytes.write(chunk["data"])
        return decode_mp3_to_pcm(mp3_bytes, target_sr=target_sr)
    except Exception as e:
        print(f"[TTS 경고]: '{safe_text}' ({e})")
        return np.array([], dtype=np.int16)

stt_model = None
session_active = False
current_user_code = "ko"
current_learn_code = "en"
chat_history = []
conversation_summary = ""
ui_chat_log = []

audio_buffer = []
pre_speech_chunk = None
is_speaking = False
silence_chunks = 0
is_processing = False

def get_stt_model():
    global stt_model
    if stt_model is None:
        print("1/2. 한·영 STT 모델(Whisper) 로딩 중...")
        stt_model = WhisperModel("small", device="cpu", compute_type="int8")
    return stt_model

def manage_memory_and_summarize(max_recent_messages: int = 6):
    global chat_history, conversation_summary
    if len(chat_history) <= max_recent_messages + 1:
        return

    base_system = chat_history[0]
    dialog_messages = chat_history[1:]
    to_summarize = dialog_messages[:-max_recent_messages]
    recent_messages = dialog_messages[-max_recent_messages:]

    old_text = "\n".join([f"{m['role']}: {m['content']}" for m in to_summarize])
    summary_prompt = (
        f"Previous summary: {conversation_summary}\n"
        f"New lines:\n{old_text}\n\n"
        "Summarize the key topics and user's context in 2 short sentences."
    )

    res = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": summary_prompt}],
    )
    conversation_summary = clean_for_tts(res["message"]["content"])

    updated_system = base_system.copy()
    updated_system["content"] += f"\n\n[Conversation Context]: {conversation_summary}"
    chat_history = [updated_system] + recent_messages

async def generate_bilingual_tts_audio(segments_info: list[tuple[str, str, str, str]]) -> tuple[int, np.ndarray] | None:
    pcm_chunks = []
    # 문장 사이 0.25초(6000 샘플 @ 24kHz) 자연스러운 호흡 간격
    pause_samples = np.zeros(int(24000 * 0.25), dtype=np.int16)

    for idx, (_, text, voice_id, _) in enumerate(segments_info):
        chunk = await synthesize_segment(text, voice_id, target_sr=24000)
        if len(chunk) > 0:
            if idx > 0 and pcm_chunks:
                pcm_chunks.append(pause_samples)
            pcm_chunks.append(chunk)

    if not pcm_chunks:
        return None
    return (24000, np.concatenate(pcm_chunks))

def resample_to_16k_float32(sr: int, audio_data: np.ndarray) -> np.ndarray:
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)
    if audio_data.dtype != np.float32:
        max_val = np.iinfo(audio_data.dtype).max if np.issubdtype(audio_data.dtype, np.integer) else 1.0
        audio_data = audio_data.astype(np.float32) / max_val

    if sr == 16000:
        return audio_data

    int16_data = np.clip(audio_data * 32767.0, -32768, 32767).astype(np.int16)
    in_frame = av.AudioFrame.from_ndarray(int16_data.reshape(1, -1), format="s16", layout="mono")
    in_frame.sample_rate = sr
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    out_chunks = [f.to_ndarray().flatten() for f in resampler.resample(in_frame)]
    return np.concatenate(out_chunks) if out_chunks else audio_data

def process_turn(full_audio_16k: np.ndarray):
    global ui_chat_log
    model = get_stt_model()
    user_cfg = LANG_BY_CODE[current_user_code]
    learn_cfg = LANG_BY_CODE[current_learn_code]

    segments, _ = model.transcribe(
        full_audio_16k,
        language=None,
        initial_prompt="Korean and English bilingual conversation.",
        vad_filter=True,
    )
    user_text = "".join([seg.text for seg in segments]).strip()

    if not user_text or len(user_text) < 2:
        return None

    print(f"\n[학습자]: {user_text}")
    chat_history.append({"role": "user", "content": user_text})
    ui_chat_log.append({"role": "user", "content": user_text})

    res = ollama.chat(
        model=MODEL_NAME,
        messages=chat_history,
        format="json",
    )
    raw_reply = res["message"]["content"]
    display_reply, segments_info = parse_tutor_response(
        raw_reply, user_cfg["code"], learn_cfg["code"]
    )

    if not display_reply:
        return None

    print(f"[AI 튜터]: {display_reply}")
    chat_history.append({"role": "assistant", "content": raw_reply})
    ui_chat_log.append({"role": "assistant", "content": display_reply})
    manage_memory_and_summarize(max_recent_messages=6)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    audio_output = loop.run_until_complete(generate_bilingual_tts_audio(segments_info))
    loop.close()
    return audio_output

def stream_audio_listener(audio_chunk):
    global session_active, audio_buffer, pre_speech_chunk, is_speaking, silence_chunks, is_processing

    if not session_active or audio_chunk is None or is_processing:
        return gr.skip(), gr.skip(), gr.skip()

    sr, data = audio_chunk
    if data is None or len(data) == 0:
        return gr.skip(), gr.skip(), gr.skip()

    samples_16k = resample_to_16k_float32(sr, data)
    rms = float(np.sqrt(np.mean(samples_16k ** 2)))

    SPEECH_THRESHOLD = 0.015
    SILENCE_LIMIT = 2
    MAX_CHUNKS = 30

    if rms > SPEECH_THRESHOLD:
        status_update = gr.skip()
        if not is_speaking:
            print("-> [말하기 감지 시작]")
            is_speaking = True
            status_update = "**[듣는 중]** 말씀이 끝나면 자동으로 답변합니다."
            if pre_speech_chunk is not None:
                audio_buffer.append(pre_speech_chunk)
        silence_chunks = 0
        audio_buffer.append(samples_16k)
        return gr.skip(), gr.skip(), status_update
    else:
        if is_speaking:
            audio_buffer.append(samples_16k)
            silence_chunks += 1
            if silence_chunks >= SILENCE_LIMIT or len(audio_buffer) >= MAX_CHUNKS:
                print("-> [말하기 종료 감지] 튜터 답변 생성 중...")
                is_speaking = False
                silence_chunks = 0
                full_audio = np.concatenate(audio_buffer)
                audio_buffer = []
                pre_speech_chunk = None

                is_processing = True
                try:
                    ai_audio = process_turn(full_audio)
                    done_status = "**[대화 진행 중]** 편하게 대화를 이어가세요."
                    if ai_audio is not None:
                        return ui_chat_log.copy(), ai_audio, done_status
                    else:
                        return gr.skip(), gr.skip(), done_status
                finally:
                    is_processing = False
        else:
            pre_speech_chunk = samples_16k

    return gr.skip(), gr.skip(), gr.skip()

def start_session(direction_label):
    global session_active, current_user_code, current_learn_code
    global chat_history, conversation_summary, ui_chat_log, audio_buffer, pre_speech_chunk, is_speaking, silence_chunks

    user_code, learn_code = DIRECTIONS[direction_label]
    if user_code == learn_code:
        return (
            "**[안내]** 사용자 언어와 배우는 언어를 다르게 선택해 주세요.",
            gr.update(interactive=True),
            gr.update(interactive=False),
            gr.update(interactive=True),
            [],
            None,
        )

    session_active = True
    current_user_code = user_code
    current_learn_code = learn_code

    user_cfg = LANG_BY_CODE[user_code]
    learn_cfg = LANG_BY_CODE[learn_code]

    chat_history = [build_tutor_system_prompt(user_cfg["name"], learn_cfg["name"])]
    conversation_summary = ""
    ui_chat_log = []
    audio_buffer = []
    pre_speech_chunk = None
    is_speaking = False
    silence_chunks = 0

    print(f"\n=== [회화 세션 시작] {direction_label} ===")
    return (
        f"**[대화 진행 중]** {direction_label} — 편하게 말씀해 주세요.",
        gr.update(interactive=False),
        gr.update(interactive=True),
        gr.update(interactive=False),
        [],
        None,
    )

def stop_session():
    global session_active, audio_buffer, pre_speech_chunk, is_speaking
    session_active = False
    audio_buffer = []
    pre_speech_chunk = None
    is_speaking = False
    print("\n=== [회화 세션 종료] ===")
    return (
        "**[종료됨]** 대화 시작하기 버튼을 누르면 새 대화가 시작됩니다.",
        gr.update(interactive=True),
        gr.update(interactive=False),
        gr.update(interactive=True),
    )

mic_start_js = """
(direction_label) => {
    try {
        const micBox = document.querySelector('#hidden-mic');
        if (micBox) {
            const recordBtn = micBox.querySelector('button.record-button, button[aria-label*="Record"], button');
            if (recordBtn && !recordBtn.classList.contains('stop-button')) {
                recordBtn.click();
            }
        }
    } catch (e) {}
    return [direction_label];
}
"""

mic_stop_js = """
() => {
    try {
        const micBox = document.querySelector('#hidden-mic');
        if (micBox) {
            const stopBtn = micBox.querySelector('button.stop-button, button[aria-label*="Stop"], button');
            if (stopBtn) {
                stopBtn.click();
            }
        }
    } catch (e) {}
    return [];
}
"""

custom_css = """
#hidden-audio-row {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
}
"""

def create_demo():
    with gr.Blocks(title="실시간 한·영 AI 회화 파트너", theme=gr.themes.Soft(), css=custom_css) as demo:
        gr.Markdown("## 실시간 한·영 AI 회화 파트너")
        status_box = gr.Markdown("**[대기 중]** 학습 방향을 선택한 뒤 대화 시작하기 버튼을 눌러주세요.")

        with gr.Row():
            direction_radio = gr.Radio(
                choices=list(DIRECTIONS.keys()),
                value="한국어 → 영어 회화 (Korean → English)",
                label="학습 방향 선택",
                scale=3,
            )
            with gr.Column(scale=1):
                start_btn = gr.Button("대화 시작하기", variant="primary", size="lg")
                stop_btn = gr.Button("대화 종료하기", variant="stop", size="lg", interactive=False)

        chatbot = gr.Chatbot(
            label="대화 기록",
            height=420,
            type="messages",
        )

        # 화면에서 숨겨지고 시작/종료 버튼과 자동 연동되는 오디오 입출력 영역
        with gr.Row(elem_id="hidden-audio-row"):
            mic_input = gr.Audio(
                sources=["microphone"],
                streaming=True,
                elem_id="hidden-mic",
            )
            speaker_output = gr.Audio(
                autoplay=True,
                elem_id="hidden-speaker",
            )

        mic_input.stream(
            fn=stream_audio_listener,
            inputs=[mic_input],
            outputs=[chatbot, speaker_output, status_box],
        )

        start_btn.click(
            fn=start_session,
            inputs=[direction_radio],
            outputs=[status_box, start_btn, stop_btn, direction_radio, chatbot, speaker_output],
            js=mic_start_js,
        )

        stop_btn.click(
            fn=stop_session,
            outputs=[status_box, start_btn, stop_btn, direction_radio],
            js=mic_stop_js,
        )

    return demo

if __name__ == "__main__":
    get_stt_model()
    print("2/2. 실시간 한·영 AI 회화 파트너 서버 시작 중...")
    demo = create_demo()
    demo.launch()


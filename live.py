import asyncio
import time
from contextlib import ExitStack
from datetime import datetime

import numpy as np
import sounddevice as sd
from google.genai import types

import db
from agent import client, MODEL, CONFIG, run_tool

# ------------------------------------------------------------------
# Audio settings
# ------------------------------------------------------------------
MIC_RATE = 48000            # system mic capture rate
OUT_RATE = 24000            # Gemini returns 24 kHz PCM
BLOCK = 960                 # 20 ms at 48 kHz

# ------------------------------------------------------------------
# Switches (these apply to the SYSTEM mic mode; browser mode has its own echo cancellation)
# ------------------------------------------------------------------
HEADPHONES = False          # True  -> no gating, you can interrupt the bot (needs headphones)
                            # False -> speakers: mic is muted while the bot talks (no echo loop)
ECHO_TAIL = 0.6             # seconds to keep mic muted after bot audio ends (speaker mode)
MIC_GAIN = 1.5              # keep low: high gain amplifies echo and clips
USE_DENOISE = False         # optional Pipecat RNNoise (system mic only)
GREETING_TEST = False       # True -> bot speaks first
DEBUG = False               # True -> print every message received from Gemini

LIVE_CONFIG = types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    tools=CONFIG["tools"],
    system_instruction=CONFIG["system_instruction"],
    input_audio_transcription={},
    output_audio_transcription={},
    realtime_input_config=types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(
            disabled=False,
            start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
            end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_LOW,
            prefix_padding_ms=200,
            silence_duration_ms=800,
        )
    ),
    speech_config=types.SpeechConfig(language_code="en-US"),
)


def to_16k(block: np.ndarray) -> np.ndarray:
    """int16 mono 48 kHz -> int16 mono 16 kHz (average of 3 samples = crude low-pass)."""
    n = (len(block) // 3) * 3
    if n == 0:
        return np.zeros(0, dtype=np.int16)
    return block[:n].astype(np.float32).reshape(-1, 3).mean(axis=1).astype(np.int16)


def apply_gain(block: np.ndarray, gain: float) -> np.ndarray:
    if gain == 1.0:
        return block
    return np.clip(block.astype(np.float32) * gain, -32768, 32767).astype(np.int16)


async def make_denoiser():
    """Optional Pipecat RNNoise. Returns (async filter fn, async stop fn) or (None, None)."""
    if not USE_DENOISE:
        return None, None
    try:
        from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter
        f = RNNoiseFilter()
        await f.start(MIC_RATE)
        print("[denoise] RNNoise ready")
        return f.filter, f.stop
    except Exception as e:
        print(f"[denoise] disabled, could not start: {e!r}")
        return None, None


async def run_live(stop: asyncio.Event, on_event=lambda k, v: print(k.upper(), v), bridge=None):
    """
    bridge=None  -> use the system mic / speaker (sounddevice). This is what
                    `python live.py` does.
    bridge=<BrowserBridge> -> mic and speaker live in the browser.
    """
    browser = bridge is not None

    db.init_db()
    session_id = db.start_session(model=MODEL)
    on_event("session", session_id)

    loop = asyncio.get_running_loop()
    mic_q: asyncio.Queue = asyncio.Queue(maxsize=200)     # system-mic mode only
    play_q: asyncio.Queue = asyncio.Queue()               # system-mic mode only
    play_end = {"t": 0.0}

    denoise = denoise_stop = None
    mic = speaker = None

    if not browser:
        denoise, denoise_stop = await make_denoiser()

        def _put_mic(data: bytes):
            if mic_q.full():
                try:
                    mic_q.get_nowait()          # drop oldest, never build up lag
                except asyncio.QueueEmpty:
                    pass
            mic_q.put_nowait(data)

        def mic_cb(indata, frames, time_info, status):
            if status:
                print("mic status:", status)
            try:
                loop.call_soon_threadsafe(_put_mic, bytes(indata))
            except RuntimeError:
                pass                            # loop closed

        mic = sd.RawInputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                                blocksize=BLOCK, callback=mic_cb)
        speaker = sd.RawOutputStream(samplerate=OUT_RATE, channels=1, dtype="int16")

    heard_buf, said_buf = [], []
    ts = {"user": None, "bot": None}

    def flush_turn():
        user_text, bot_text = "".join(heard_buf).strip(), "".join(said_buf).strip()
        heard_buf.clear()
        said_buf.clear()
        try:
            if user_text:
                db.add_message(session_id, "user", user_text, created_at=ts["user"])
            if bot_text:
                db.add_message(session_id, "assistant", bot_text, created_at=ts["bot"])
        except Exception as e:
            print("db error:", repr(e))
        ts["user"] = ts["bot"] = None

    def clear_local_playback():
        while not play_q.empty():
            try:
                play_q.get_nowait()
            except asyncio.QueueEmpty:
                break
        play_end["t"] = 0.0

    try:
        if browser:
            await bridge.start()
            on_event("status", f"Browser audio ready on ws://{bridge.host}:{bridge.port}. "
                               "Click 'Enable browser mic' on the page if you haven't.")

        async with client.aio.live.connect(model=MODEL, config=LIVE_CONFIG) as session:
            if browser:
                on_event("status", "Connected to Gemini. Speak into your browser mic.")
            else:
                on_event("status", "Connected. Speak now."
                         + ("" if HEADPHONES else " (speaker mode: wait for the bot to finish)"))

            if GREETING_TEST:
                await session.send_realtime_input(text="Say hello in one short sentence.")

            # ---------------- mic -> Gemini (system mic) ----------------
            async def send_mic_local():
                n = 0
                muted_blocks = 0
                while not stop.is_set():
                    raw = await mic_q.get()

                    # Speaker mode: don't feed the bot's own voice back to itself.
                    if not HEADPHONES and time.monotonic() < play_end["t"] + ECHO_TAIL:
                        muted_blocks += 1
                        continue

                    block = apply_gain(np.frombuffer(raw, dtype=np.int16), MIC_GAIN)

                    if denoise:
                        try:
                            cleaned = await denoise(block.tobytes())
                        except Exception as e:
                            print("[denoise] error:", repr(e))
                            cleaned = block.tobytes()
                        if not cleaned:         # filter still buffering
                            continue
                        block = np.frombuffer(cleaned, dtype=np.int16)

                    clean = to_16k(block)
                    if clean.size == 0:
                        continue

                    n += 1
                    if n % 100 == 0:
                        print(f"[mic] level={int(np.abs(clean).mean())} muted_blocks={muted_blocks}")

                    await session.send_realtime_input(
                        audio=types.Blob(data=clean.tobytes(), mime_type="audio/pcm;rate=16000")
                    )

            # ---------------- mic -> Gemini (browser) ----------------
            async def send_mic_browser():
                while not stop.is_set():
                    pcm16k = await bridge.in_q.get()        # already int16 mono 16 kHz
                    await session.send_realtime_input(
                        audio=types.Blob(data=pcm16k, mime_type="audio/pcm;rate=16000")
                    )

            # ---------------- Gemini -> speaker (system) ----------------
            async def play_local():
                while not stop.is_set():
                    data = await play_q.get()
                    await asyncio.to_thread(speaker.write, data)

            # ---------------- receive ----------------
            async def receive():
                while not stop.is_set():
                    async for r in session.receive():
                        sc = r.server_content
                        if DEBUG:
                            print(f"[rx] audio={bool(r.data)} content={bool(sc)} tool={bool(r.tool_call)}")

                        if r.data:
                            if browser:
                                await bridge.send_audio(r.data)
                            else:
                                now = time.monotonic()
                                play_end["t"] = max(now, play_end["t"]) + len(r.data) / (OUT_RATE * 2)
                                play_q.put_nowait(r.data)

                        if sc:
                            if sc.input_transcription and sc.input_transcription.text:
                                ts["user"] = ts["user"] or datetime.now()
                                heard_buf.append(sc.input_transcription.text)
                                on_event("heard", sc.input_transcription.text)
                            if sc.output_transcription and sc.output_transcription.text:
                                ts["bot"] = ts["bot"] or datetime.now()
                                said_buf.append(sc.output_transcription.text)
                                on_event("said", sc.output_transcription.text)
                            if sc.interrupted:
                                db.add_event(session_id, "interrupted")
                                if browser:
                                    await bridge.send_clear()
                                else:
                                    clear_local_playback()
                                flush_turn()
                            if sc.turn_complete:
                                flush_turn()

                        if r.tool_call:
                            frs = []
                            for fc in r.tool_call.function_calls:
                                t0 = time.perf_counter()
                                args = dict(fc.args or {})
                                try:
                                    # run in a thread so audio is never blocked
                                    result = await asyncio.to_thread(run_tool, fc.name, args)
                                except Exception as e:
                                    result = {"error": repr(e)}
                                if not isinstance(result, dict):
                                    result = {"result": result}
                                db.add_tool_call(session_id, fc.name, args, result, call_id=fc.id,
                                                 duration_ms=int((time.perf_counter() - t0) * 1000))
                                on_event("tool", {"name": fc.name, "args": args, "result": result})
                                frs.append(types.FunctionResponse(id=fc.id, name=fc.name, response=result))
                            await session.send_tool_response(function_responses=frs)

            with ExitStack() as stack:
                if not browser:
                    stack.enter_context(mic)
                    stack.enter_context(speaker)

                coros = [receive, send_mic_browser] if browser else [receive, send_mic_local, play_local]
                tasks = [asyncio.create_task(f()) for f in coros]
                stop_task = asyncio.create_task(stop.wait())
                done, _ = await asyncio.wait([*tasks, stop_task],
                                             return_when=asyncio.FIRST_COMPLETED)
                for t in tasks:
                    t.cancel()
                stop_task.cancel()
                await asyncio.gather(*tasks, stop_task, return_exceptions=True)
                for t in done:                      # surface any task crash
                    if t is not stop_task and not t.cancelled() and t.exception():
                        raise t.exception()
    except Exception as e:
        db.add_event(session_id, "error", repr(e))
        on_event("error", repr(e))
        raise
    finally:
        flush_turn()
        if denoise_stop:
            try:
                await denoise_stop()
            except Exception:
                pass
        if bridge is not None:
            await bridge.stop()
        db.end_session(session_id)


if __name__ == "__main__":
    # Standalone: system mic and speaker, no Streamlit needed.
    async def main():
        stop = asyncio.Event()
        await run_live(stop)

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
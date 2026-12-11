import io
import wave
import asyncio
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

MODEL = "gemini-3.8-live"
client = genai.Client(http_options={"api_version": "v1beta"})


# ---------- Tools ----------
def get_current_updates(category: str = "general", limit: int = 2) -> dict:
    updates = [
        {"title": "AI technology is evolving", "description": "New AI tools are transforming industries.", "source": "Dummy News", "time": "10 minutes ago"},
        {"title": "Global business developments", "description": "Businesses are adapting to new technologies.", "source": "Dummy News", "time": "20 minutes ago"},
    ]
    return {"success": True, "category": category, "updates": updates[:limit]}


def get_weather(city: str) -> dict:
    return {"success": True, "city": city, "temperature": 28, "feels_like": 30,
            "condition": "Partly Cloudy", "humidity": 65, "wind_speed": 12, "unit": "Celsius"}


def run_tool(name: str, args: dict) -> dict:
    args = args or {}
    if name == "get_current_updates":
        return get_current_updates(**args)
    if name == "get_weather":
        return get_weather(**args)
    return {"error": f"Unknown tool {name}"}


curr_tool = {
    "name": "get_current_updates",
    "description": "Retrieve the latest updates and news based on a specific category.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "category": {"type": "STRING", "description": "technology, business, sports, world, politics, entertainment, or general."},
            "limit": {"type": "INTEGER", "description": "Maximum number of updates to retrieve."},
        },
        "required": ["category"],
    },
}

weather_tool = {
    "name": "get_weather",
    "description": "Get current weather information for a specified city.",
    "parameters": {
        "type": "OBJECT",
        "properties": {"city": {"type": "STRING", "description": "City name."}},
        "required": ["city"],
    },
}

CONFIG = {
    "response_modalities": ["AUDIO"],
    "tools": [{"function_declarations": [curr_tool, weather_tool]}],
    "system_instruction": (
        "You are a helpful voice assistant. For weather questions call get_weather. "
        "For news or updates call get_current_updates. After the tool returns, "
        "summarize the result in one or two spoken sentences."
    ),
    "input_audio_transcription": {},
    "output_audio_transcription": {},
}


# ---------- Audio helpers ----------
def wav_to_pcm(wav_bytes: bytes) -> bytes:
    """Validate a WAV (16 kHz, mono, 16-bit) and return raw PCM + 1s of silence."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(
                f"Need 16kHz/mono/16-bit, got {w.getframerate()}Hz/"
                f"{w.getnchannels()}ch/{w.getsampwidth() * 8}-bit"
            )
        pcm = w.readframes(w.getnframes())
    return pcm + b"\x00\x00" * 16000  # trailing silence helps end-of-speech detection


def pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


# ---------- Main entry point ----------
async def _run_turn(pcm: bytes) -> dict:
    audio_out = bytearray()
    heard, said, tool_calls = [], [], []

    async with client.aio.live.connect(model=MODEL, config=CONFIG) as session:
        await session.send_realtime_input(
            audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
        )
        await session.send_realtime_input(audio_stream_end=True)

        tool_called = False
        audio_after_tool = False
        done = False

        # Keep calling receive(): one call may end at the tool-call turn,
        # and the spoken answer comes in a later call.
        while not done:
            async for response in session.receive():
                if response.data is not None:
                    audio_out.extend(response.data)
                    if tool_called:
                        audio_after_tool = True

                sc = response.server_content
                if sc:
                    if sc.input_transcription and sc.input_transcription.text:
                        heard.append(sc.input_transcription.text)
                    if sc.output_transcription and sc.output_transcription.text:
                        said.append(sc.output_transcription.text)
                    if sc.turn_complete:
                        # Finished only if no tool was needed, or the answer after it arrived
                        if not tool_called or audio_after_tool:
                            done = True

                if response.tool_call:
                    tool_called = True
                    function_responses = []
                    for fc in response.tool_call.function_calls:
                        result = run_tool(fc.name, fc.args)
                        tool_calls.append(
                            {"name": fc.name, "args": dict(fc.args or {}), "result": result}
                        )
                        function_responses.append(
                            types.FunctionResponse(id=fc.id, name=fc.name, response=result)
                        )
                    await session.send_tool_response(function_responses=function_responses)

                if done:
                    break

    return {
        "audio": pcm_to_wav(bytes(audio_out)) if audio_out else None,
        "heard": "".join(heard),
        "said": "".join(said),
        "tool_calls": tool_calls,
    }

def run_voice_turn(wav_bytes: bytes, timeout: int = 40) -> dict:
    """Sync wrapper: WAV bytes in -> dict with audio, transcripts, tool calls."""
    pcm = wav_to_pcm(wav_bytes)
    return asyncio.run(asyncio.wait_for(_run_turn(pcm), timeout=timeout))
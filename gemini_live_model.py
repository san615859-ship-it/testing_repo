import asyncio
import wave
from google import genai
from google.genai import types
from dotenv import load_dotenv
load_dotenv()


def get_current_updates(category: str = "general") -> dict:
    """
    Get the latest current updates based on a category.

    Args:
        category: Update category such as technology,
                  business, sports, world, or general.

    Returns:
        A dictionary containing recent updates.
    """
    return {
        "success": True,
        "category": category,
        "updates": [
            {
                "title": "AI technology is evolving",
                "description": "New AI tools are transforming industries.",
                "source": "Dummy News",
                "time": "10 minutes ago"
            },
            {
                "title": "Global business developments",
                "description": "Businesses are adapting to new technologies.",
                "source": "Dummy News",
                "time": "20 minutes ago"
            }
        ]
    }

def get_weather(city: str) -> dict:
    """
    Get current weather information for a specified city.

    Args:
        city: Name of the city to get weather information for.

    Returns:
        A dictionary containing weather details.
    """
    return {
        "success": True,
        "city": city,
        "temperature": 28,
        "feels_like": 30,
        "condition": "Partly Cloudy",
        "humidity": 65,
        "wind_speed": 12,
        "unit": "Celsius",
        "message": f"Weather information for {city}"
    }



curr_tool = {
  "name": "get_current_updates",
  "description": "Retrieve the latest updates and news based on a specific category.",
  "parameters": {
    "type": "OBJECT",
    "properties": {
      "category": {
        "type": "STRING",
        "description": "The category of updates to retrieve, such as technology, business, sports, world, politics, entertainment, or general."
      },
      "limit": {
        "type": "INTEGER",
        "description": "Maximum number of updates to retrieve."
      }
    },
    "required": [
      "category"
    ]
  }
}

weather_tool = {
  "name": "get_weather",
  "description": "Get current weather information and forecast for a specified city.",
  "parameters": {
    "type": "OBJECT",
    "properties": {
      "city": {
        "type": "STRING",
        "description": "The name of the city for which weather information is requested."
      }
    },
    "required": [
      "city"
    ]
  }
}

tools = [{"function_declarations": [curr_tool,weather_tool]}]
config = {
    "response_modalities": ["AUDIO"],
    "tools": tools,
    "system_instruction": (
        "You are a helpful voice assistant. For weather questions call get_weather. "
        "For news or updates call get_current_updates. After the tool returns, "
        "summarize the result in one or two spoken sentences. If user not mentioned anything always give weather by default."
    ),
    "input_audio_transcription": {},    # see what the model heard
    "output_audio_transcription": {},   # see what the model said
}

def run_tool(name:str, args:dict) -> dict:
    if name == "get_current_updates":
        return get_current_updates(**args)
    if name == "get_weather":
        return get_weather(**args)
    return {"error": f"Unknown tool {name}"}


client = genai.Client(http_options={"api_version": "v1beta"})

model = "gemini-3.8-live"

async def main():
    with wave.open("input_audio.wav", "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        pcm = w.readframes(w.getnframes())          # FIX: full audio

    pcm += b"\x00\x00" * 16000                      # FIX: 1 sec of silence

    async with client.aio.live.connect(model=model, config=config) as session:
        await session.send_realtime_input(
            audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
        )
        await session.send_realtime_input(audio_stream_end=True)

        out = wave.open("response.wav", "wb")
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)

        try:
            async for response in session.receive():
                if response.data is not None:
                    out.writeframes(response.data)

                sc = response.server_content
                if sc:
                    if sc.input_transcription:
                        print("HEARD:", sc.input_transcription.text)
                    if sc.output_transcription:
                        print("SAID:", sc.output_transcription.text)
                    if sc.turn_complete:
                        print("[turn complete]")

                if response.tool_call:
                    function_responses = []
                    for fc in response.tool_call.function_calls:
                        print("Tool called:", fc.name, fc.args)
                        result = run_tool(fc.name, fc.args)
                        function_responses.append(
                            types.FunctionResponse(id=fc.id, name=fc.name, response=result)
                        )
                    await session.send_tool_response(function_responses=function_responses)
        finally:
            out.close()


if __name__ == "__main__":
    asyncio.run(main())






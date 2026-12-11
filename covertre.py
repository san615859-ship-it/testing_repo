from pydub import AudioSegment

audio = AudioSegment.from_file("input_audio.m4a", format="m4a")

audio = audio.set_channels(1).set_frame_rate(16000)

audio.export("input_audio.wav", format="wav")
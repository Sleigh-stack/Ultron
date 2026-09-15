from faster_whisper import WhisperModel
import sounddevice as sd
import scipy.io.wavfile as wav

print("Loading Whisper...")
model = WhisperModel("base", device="cpu", compute_type="int8")

print("Speak now...")

audio = sd.rec(
    int(5 * 16000),
    samplerate=16000,
    channels=1,
    dtype="int16"
)

sd.wait()

wav.write("voice.wav", 16000, audio)

print("Transcribing...")

segments, info = model.transcribe("voice.wav")

text = ""

for segment in segments:
    text += segment.text

print("You said:", text)
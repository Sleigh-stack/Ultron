import ollama
import sounddevice as sd
import scipy.io.wavfile as wav
from faster_whisper import WhisperModel
import pyttsx3
import tempfile
import os

print("Loading Whisper...")
whisper = WhisperModel("base", device="cpu", compute_type="int8")

tts = pyttsx3.init()
tts.setProperty("rate", 180)

client = ollama.Client(host="http://127.0.0.1:11434")

def listen():
    print("\nSpeak now...")

    fs = 16000
    seconds = 5

    audio = sd.rec(
        int(seconds * fs),
        samplerate=fs,
        channels=1,
        dtype="int16"
    )
    sd.wait()

    file = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ).name

    wav.write(file, fs, audio)

    print("Transcribing...")

    segments, _ = whisper.transcribe(
        file,
        vad_filter=True
    )

    text = " ".join(
        segment.text for segment in segments
    )

    os.remove(file)

    return text.strip()


def ask_ultron(text):
    response = client.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role":"system",
                "content":
                "You are ULTRON. Answer directly. Keep responses short."
            },
            {
                "role":"user",
                "content":text
            }
        ],
        options={
            "temperature":0.2,
            "num_predict":80
        }
    )

    return response["message"]["content"]


def speak(text):
    print("ULTRON:", text)
    tts.say(text)
    tts.runAndWait()


print("ULTRON VOICE ONLINE")

while True:
    try:
        user = listen()

        if not user:
            continue

        print("You:", user)

        if "exit" in user.lower() or "shutdown" in user.lower():
            speak("Shutting down.")
            break

        answer = ask_ultron(user)
        speak(answer)

    except KeyboardInterrupt:
        print("\nOffline")
        break
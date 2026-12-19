"""Voice assistant pipeline: speech -> text -> understanding -> response -> speech.

    mic / wav --> SpeechToText (Whisper) --> IntentModel (TF-IDF + LogReg)
              --> ResponseGenerator --> TextToSpeech (pyttsx3) --> speaker

Every stage is a small class with one method, so any stage can be swapped
(for example, a different STT engine) without touching the others.

Examples:
    python src/pipeline.py --mic                 # talk to it
    python src/pipeline.py --wav question.wav    # one audio file
    python src/pipeline.py --text "my card has not arrived"   # skip STT
    python src/pipeline.py --text "..." --no-speak            # skip TTS
"""
from __future__ import annotations

import argparse
import json
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE.parent / "outputs" / "intent_model.joblib"
DEFAULT_RESPONSES = HERE / "responses.json"
SAMPLE_RATE = 16_000


def wav_to_array(source) -> np.ndarray:
    """Read a PCM WAV (file path or raw bytes) as float32 mono 16 kHz.

    Uses only the standard library and numpy, so it does not depend on the PyAV/ffmpeg
    decoder that faster-whisper otherwise uses for audio files (that decoder is the
    part that breaks with some PyAV versions).
    """
    import io

    handle = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    with wave.open(handle, "rb") as w:
        channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes")
    if channels > 1:
        x = x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE and len(x):
        positions = np.arange(int(len(x) * SAMPLE_RATE / rate)) * (rate / SAMPLE_RATE)
        x = np.interp(positions, np.arange(len(x)), x)
    return np.ascontiguousarray(x, dtype=np.float32)


# --------------------------------------------------------------------------
# Stage 1: speech to text
# --------------------------------------------------------------------------
class SpeechToText:
    """Local Whisper via faster-whisper. The model downloads on first use."""

    def __init__(self, model_size: str = "base.en", device: str = "cpu"):
        from faster_whisper import WhisperModel  # imported lazily: heavy

        self.model = WhisperModel(model_size, device=device, compute_type="int8")

    def transcribe(self, audio) -> str:
        """`audio` is a path to an audio file or a float32 mono 16 kHz numpy array."""
        if isinstance(audio, (str, Path)) and str(audio).lower().endswith(".wav"):
            try:
                audio = wav_to_array(audio)  # avoids the PyAV decoder for plain WAV files
            except (wave.Error, EOFError, ValueError):
                pass  # unusual WAV (for example float samples): let faster-whisper try
        segments, _ = self.model.transcribe(audio, language="en", beam_size=5,
                                            vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()


def record_until_silence(max_seconds: float = 12.0, silence_seconds: float = 0.9,
                         start_threshold: float = 0.015) -> np.ndarray:
    """Record from the default microphone: wait for speech, stop after a pause."""
    import sounddevice as sd

    block = int(0.03 * SAMPLE_RATE)
    frames, started, quiet = [], False, 0.0
    t0 = time.time()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=block) as stream:
        while time.time() - t0 < max_seconds:
            data, _ = stream.read(block)
            chunk = data[:, 0]
            loud = float(np.sqrt(np.mean(chunk ** 2))) > start_threshold
            if loud:
                started, quiet = True, 0.0
            elif started:
                quiet += block / SAMPLE_RATE
            if started:
                frames.append(chunk)
                if quiet >= silence_seconds:
                    break
    return np.concatenate(frames) if frames else np.zeros(0, dtype="float32")


# --------------------------------------------------------------------------
# Stage 2: understanding (intent classification)
# --------------------------------------------------------------------------
@dataclass
class Understanding:
    intent: str | None          # None means "not confident enough"
    confidence: float
    top3: list[tuple[str, float]] = field(default_factory=list)


class IntentModel:
    def __init__(self, model_path: Path = DEFAULT_MODEL, threshold: float = 0.40):
        self.model = joblib.load(model_path)
        self.threshold = threshold  # 0.40 -> ~95% of queries answered at ~94% accuracy

    def understand(self, text: str) -> Understanding:
        proba = self.model.predict_proba([text.lower()])[0]
        order = np.argsort(proba)[::-1][:3]
        top3 = [(str(self.model.classes_[i]), float(proba[i])) for i in order]
        best, conf = top3[0]
        return Understanding(best if conf >= self.threshold else None, conf, top3)


# --------------------------------------------------------------------------
# Stage 3: response generation
# --------------------------------------------------------------------------
def pretty(intent: str) -> str:
    return intent.replace("_", " ").replace("?", "").strip().lower()


class ResponseGenerator:
    def __init__(self, path: Path = DEFAULT_RESPONSES):
        self.templates = json.loads(Path(path).read_text(encoding="utf-8"))

    def respond(self, u: Understanding | None, heard: str) -> str:
        if not heard.strip():
            return "Sorry, I did not catch that. Could you say it again?"
        if u is None or u.intent is None:
            # Only offer guesses when the model is at least somewhat close;
            # for clearly off-topic input, guesses would just be confusing.
            if u and len(u.top3) >= 2 and u.confidence >= 0.25:
                a, b = pretty(u.top3[0][0]), pretty(u.top3[1][0])
                return (f"I am not sure I understood. Is this about {a}, "
                        f"or about {b}? Please rephrase.")
            return ("Sorry, I can only help with banking questions such as cards, "
                    "transfers, top-ups and verification. Could you rephrase that?")
        return self.templates.get(u.intent, "Sorry, I do not have an answer for that yet.")


# --------------------------------------------------------------------------
# Stage 4: text to speech
# --------------------------------------------------------------------------
class TextToSpeech:
    """Offline TTS with pyttsx3 (SAPI5 on Windows, NSSpeech on macOS, eSpeak on Linux)."""

    def __init__(self, rate: int = 170):
        self.rate = rate

    def speak(self, text: str, save_to: str | None = None) -> None:
        import pyttsx3

        # A fresh engine per call avoids pyttsx3's "runAndWait only works once" issue.
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        if save_to:
            engine.save_to_file(text, save_to)
        else:
            engine.say(text)
        engine.runAndWait()
        engine.stop()


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
@dataclass
class Turn:
    heard: str
    understanding: Understanding | None
    reply: str
    seconds: dict


class VoiceAssistant:
    def __init__(self, stt=None, nlu=None, nlg=None, tts=None):
        self.stt, self.tts = stt, tts
        self.nlu = nlu or IntentModel()
        self.nlg = nlg or ResponseGenerator()

    def handle(self, audio=None, text: str | None = None, speak: bool = True) -> Turn:
        t = {}
        t0 = time.perf_counter()
        if text is None:
            if self.stt is None:
                raise RuntimeError("No speech-to-text backend configured")
            text = self.stt.transcribe(audio)
        t["stt"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        u = self.nlu.understand(text) if text.strip() else None
        t["nlu"] = time.perf_counter() - t0

        reply = self.nlg.respond(u, text)

        t0 = time.perf_counter()
        if speak and self.tts is not None:
            self.tts.speak(reply)
        t["tts"] = time.perf_counter() - t0
        return Turn(text, u, reply, t)


def show(turn: Turn) -> None:
    print(f'  heard : "{turn.heard}"')
    if turn.understanding:
        u = turn.understanding
        label = u.intent or f"(unsure) {u.top3[0][0]}"
        alts = ", ".join(f"{n} {p:.2f}" for n, p in u.top3)
        print(f"  intent: {label}  [conf {u.confidence:.2f}]  top3: {alts}")
    print(f"  reply : {turn.reply}")
    print("  time  : " + "  ".join(f"{k}={v * 1000:.0f}ms" for k, v in turn.seconds.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mic", action="store_true", help="loop: listen, answer, repeat")
    src.add_argument("--wav", help="path to an audio file")
    src.add_argument("--text", help="skip speech recognition and use this text")
    ap.add_argument("--no-speak", action="store_true", help="print the reply only")
    ap.add_argument("--whisper-model", default="base.en",
                    help="tiny.en, base.en, small.en, ... (bigger = slower, more accurate)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    args = ap.parse_args()

    stt = None if args.text is not None else SpeechToText(args.whisper_model)
    tts = None if args.no_speak else TextToSpeech()
    bot = VoiceAssistant(stt=stt, nlu=IntentModel(Path(args.model)), tts=tts)

    if args.text is not None:
        show(bot.handle(text=args.text, speak=not args.no_speak))
    elif args.wav:
        show(bot.handle(audio=args.wav, speak=not args.no_speak))
    else:
        print("Listening. Say something (Ctrl+C to quit).")
        try:
            while True:
                audio = record_until_silence()
                if audio.size == 0:
                    continue
                show(bot.handle(audio=audio, speak=not args.no_speak))
        except KeyboardInterrupt:
            print("\nBye.")


if __name__ == "__main__":
    main()

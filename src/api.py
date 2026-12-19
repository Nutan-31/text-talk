"""Web API for the voice assistant, plus the static frontend.

    python src/api.py          then open  http://127.0.0.1:8000

Endpoints
    POST /ask         JSON {"text": "..."}              -> result (typed text, no speech engine needed)
    POST /ask-audio   multipart form, field "audio"     -> result (browser recording; needs Whisper)
    GET  /health      {"ok": true, "intents": 77}

Result shape (the contract the frontend relies on)
    {
      "heard":      "what the assistant understood as text",
      "understood": true | false,          # false = below the confidence threshold or empty speech
      "intent":     "card_arrival" | null,
      "confidence": 0.85,
      "top3":       [{"intent": "...", "confidence": 0.85}, ...],
      "reply":      "text to show and speak",
      "seconds":    {"stt": 0.9, "nlu": 0.002, "tts": 0.0}
    }

Speech output is done in the browser (speechSynthesis), so no TTS engine is needed on the server.
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import IntentModel, SpeechToText, VoiceAssistant, wav_to_array  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB is far more than a 12-second recording

app = FastAPI(title="TextTalk API")

# Only needed if the frontend is served from another local port (for example a Vite dev server).
# Restricted to localhost so it is safe to leave on.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)

_bot: VoiceAssistant | None = None
_stt: SpeechToText | None = None


def get_bot() -> VoiceAssistant:
    global _bot
    if _bot is None:
        _bot = VoiceAssistant(stt=None, nlu=IntentModel(), tts=None)
    return _bot


def get_stt() -> SpeechToText:
    """Whisper loads on the first audio request (downloads the model once)."""
    global _stt
    if _stt is None:
        _stt = SpeechToText(os.environ.get("WHISPER_MODEL", "base.en"))
    return _stt


def to_result(turn) -> dict:
    u = turn.understanding
    return {
        "heard": turn.heard,
        "understood": bool(u and u.intent),
        "intent": u.intent if u else None,
        "confidence": round(u.confidence, 3) if u else 0.0,
        "top3": [{"intent": n, "confidence": round(p, 3)} for n, p in (u.top3 if u else [])],
        "reply": turn.reply,
        "seconds": {k: round(v, 3) for k, v in turn.seconds.items()},
    }


class AskBody(BaseModel):
    text: str = Field(max_length=500)


@app.get("/health")
def health():
    return {"ok": True, "intents": len(get_bot().nlu.model.classes_)}


@app.post("/ask")
def ask(body: AskBody):
    return to_result(get_bot().handle(text=body.text, speak=False))


@app.post("/ask-audio")
def ask_audio(audio: UploadFile = File(...)):
    data = audio.file.read(MAX_AUDIO_BYTES + 1)
    if not data:
        raise HTTPException(400, "The recording was empty.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "The recording is too large.")

    try:
        stt = get_stt()
    except Exception as e:  # model missing, no internet on first run, library not installed
        raise HTTPException(503, f"Speech recognition is not available: {e}")

    def fail(e: Exception):
        logging.getLogger("uvicorn.error").exception("Audio transcription failed")
        raise HTTPException(422, f"Could not read the audio: {e}")

    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        # The frontend sends 16 kHz WAV. It is read with the standard library, so no audio
        # decoder library (PyAV/ffmpeg) is involved.
        try:
            text = stt.transcribe(wav_to_array(data))
        except Exception as e:
            fail(e)
        return to_result(get_bot().handle(text=text, speak=False))

    # Any other format (for example a webm recording from an older frontend) needs PyAV.
    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in {".webm", ".ogg", ".mp3", ".m4a", ".mp4"}:
        suffix = ".webm"  # what browsers record by default

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        path = f.name
    try:
        try:
            text = stt.transcribe(path)
        except Exception as e:
            fail(e)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return to_result(get_bot().handle(text=text, speak=False))


# Must come last: it serves the frontend at "/" without shadowing the API routes above.
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

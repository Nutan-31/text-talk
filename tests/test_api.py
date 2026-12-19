"""API checks using FastAPI's test client. Whisper is replaced by a stand-in.

Usage: python3 -I tests/test_api.py <project_root>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "src"))

from fastapi.testclient import TestClient  # noqa: E402
import api  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


class FakeSTT:
    def __init__(self, text):
        self.text = text

    def transcribe(self, path):
        assert Path(path).exists(), "temp file should exist while transcribing"
        self.seen = path
        return self.text


c = TestClient(api.app)

r = c.get("/health")
check("health", r.status_code == 200 and r.json() == {"ok": True, "intents": 77}, str(r.json()))

r = c.post("/ask", json={"text": "my card has not arrived"})
j = r.json()
check("ask: clear query", r.status_code == 200 and j["intent"] == "card_arrival" and j["understood"], f"{j['intent']} {j['confidence']}")
check("ask: result has every field", set(j) == {"heard", "understood", "intent", "confidence", "top3", "reply", "seconds"}, str(sorted(j)))
check("ask: reply is the template", "track your card" in j["reply"])

r = c.post("/ask", json={"text": "what is the weather like in paris"})
j = r.json()
check("ask: off-topic not understood", r.status_code == 200 and j["understood"] is False and j["intent"] is None and "banking" in j["reply"], f"conf {j['confidence']}")

r = c.post("/ask", json={"text": "   "})
j = r.json()
check("ask: blank text handled", r.status_code == 200 and j["understood"] is False and "did not catch" in j["reply"])

r = c.post("/ask", json={"text": "x" * 501})
check("ask: over-long text rejected", r.status_code == 422)
r = c.post("/ask", json={})
check("ask: missing text rejected", r.status_code == 422)

# audio route with a stand-in recogniser
fake = FakeSTT("I lost my card yesterday")
api._stt = fake
r = c.post("/ask-audio", files={"audio": ("speech.webm", b"\x1aE\xdf\xa3fakeaudio", "audio/webm")})
j = r.json()
check("audio: transcript flows to intent", r.status_code == 200 and j["heard"] == "I lost my card yesterday" and j["intent"] == "lost_or_stolen_card", f"{j.get('intent')}")
check("audio: temp file cleaned up", not Path(fake.seen).exists())

r = c.post("/ask-audio", files={"audio": ("speech.webm", b"", "audio/webm")})
check("audio: empty upload -> 400", r.status_code == 400)
r = c.post("/ask-audio", files={"audio": ("speech.webm", b"0" * (api.MAX_AUDIO_BYTES + 5), "audio/webm")})
check("audio: oversize upload -> 413", r.status_code == 413)
r = c.post("/ask-audio", files={"audio": ("../../evil.exe", b"abc", "audio/webm")})
check("audio: odd filename safe (suffix falls back)", r.status_code == 200 and Path(fake.seen).suffix == ".webm", Path(fake.seen).suffix)

import io  # noqa: E402
import wave  # noqa: E402

import numpy as np  # noqa: E402


class ArraySTT:
    """Records what Whisper would receive."""
    def __init__(self, text):
        self.text, self.got = text, None

    def transcribe(self, audio):
        self.got = audio
        return self.text


def make_wav(samples, rate=16000, channels=1):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


arr = ArraySTT("what is the exchange rate")
api._stt = arr
tone = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000, endpoint=False))
r = c.post("/ask-audio", files={"audio": ("speech.wav", make_wav(tone), "audio/wav")})
g = arr.got
check("wav: 16 kHz mono reaches Whisper as a float32 array (no audio decoder)",
      r.status_code == 200 and r.json()["intent"] == "exchange_rate" and isinstance(g, np.ndarray)
      and g.dtype == np.float32 and g.shape == (16000,) and abs(float(g.max()) - 0.5) < 0.01,
      f"intent={r.json().get('intent')} shape={getattr(g, 'shape', None)}")

tone44 = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, 44100, endpoint=False))
r = c.post("/ask-audio", files={"audio": ("speech.wav", make_wav(np.repeat(tone44, 2), 44100, 2), "audio/wav")})
check("wav: 44.1 kHz stereo is converted to 16 kHz mono", r.status_code == 200 and abs(arr.got.shape[0] - 16000) <= 1,
      f"shape={arr.got.shape}")

r = c.post("/ask-audio", files={"audio": ("speech.webm", make_wav(tone), "audio/webm")})
check("wav: detected from content, not from the file name", r.status_code == 200 and arr.got.shape == (16000,))

r = c.post("/ask-audio", files={"audio": ("speech.wav", b"RIFF\x00\x00\x00\x00WAVEjunkjunkjunk", "audio/wav")})
check("wav: corrupt WAV -> 422 with message", r.status_code == 422 and "Could not read" in r.json()["detail"], r.text[:80])


class BrokenSTT:
    def transcribe(self, path):
        raise RuntimeError("bad codec")

api._stt = BrokenSTT()
r = c.post("/ask-audio", files={"audio": ("speech.webm", b"abc", "audio/webm")})
check("audio: undecodable -> 422 with message", r.status_code == 422 and "bad codec" in r.json()["detail"])

api._stt = None
def boom():
    raise RuntimeError("model download failed")
api.SpeechToText = lambda *_a, **_k: boom()
r = c.post("/ask-audio", files={"audio": ("speech.webm", b"abc", "audio/webm")})
check("audio: Whisper unavailable -> 503 with message", r.status_code == 503 and "not available" in r.json()["detail"])

r = c.get("/")
check("static: index served at /", r.status_code == 200 and "TextTalk" in r.text)
r = c.get("/app.js")
check("static: app.js served", r.status_code == 200 and "API_BASE" in r.text)
r = c.get("/nothing-here")
check("static: unknown path is 404", r.status_code == 404)

r = c.options("/ask", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
check("cors: localhost dev server allowed", r.headers.get("access-control-allow-origin") == "http://localhost:5173")
r = c.options("/ask", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
check("cors: other sites not allowed", "access-control-allow-origin" not in r.headers)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)

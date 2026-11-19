"""Checks for the pipeline logic, using stand-ins for the speech engines.

Real Whisper and pyttsx3 are not exercised here; they are replaced by
FakeSTT / FakeTTS so that NLU, thresholding, response selection and the
orchestration can be verified anywhere.

Usage: python3 -I tests/test_pipeline.py <project_root>
"""
import json
import random
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "src"))

import pandas as pd  # noqa: E402
from pipeline import IntentModel, ResponseGenerator, VoiceAssistant  # noqa: E402


class FakeSTT:
    """Pretends the audio is already a transcript."""
    def transcribe(self, audio):
        return audio


class FakeTTS:
    def __init__(self):
        self.said = []

    def speak(self, text, save_to=None):
        self.said.append(text)


nlu = IntentModel(root / "outputs" / "intent_model.joblib")
nlg = ResponseGenerator(root / "src" / "responses.json")
tts = FakeTTS()
bot = VoiceAssistant(stt=FakeSTT(), nlu=nlu, nlg=nlg, tts=tts)
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


# 1. Every class the model can predict has a response template
classes = set(map(str, nlu.model.classes_))
templates = set(json.loads((root / "src" / "responses.json").read_text()))
check("templates cover all 77 intents", classes == templates,
      f"missing={sorted(classes - templates)} extra={sorted(templates - classes)}")

# 2. Orchestration: a clear question gets the right answer and is spoken
t = bot.handle(audio="Hi, I lost my card yesterday, what should I do?")
check("clear query -> lost_or_stolen_card", t.understanding.intent == "lost_or_stolen_card",
      f"got {t.understanding.intent} ({t.understanding.confidence:.2f})")
check("reply was sent to TTS", tts.said and tts.said[-1] == t.reply)

# 3. Empty transcript (silence) -> asks to repeat, no crash
t = bot.handle(audio="   ")
check("empty transcript handled", "did not catch" in t.reply, t.reply)

# 4. Out-of-domain / gibberish -> low confidence -> clarification, not a confident wrong answer
for q in ["what is the weather like in paris", "banana helicopter purple", "play some music"]:
    t = bot.handle(audio=q)
    check(f"out-of-domain rejected: '{q}'", t.understanding.intent is None,
          f"conf={t.understanding.confidence:.2f}, reply='{t.reply[:60]}...'")

# 5. End-to-end accuracy on the held-out test set, with simulated transcription noise
test = pd.read_csv(root / "data" / "test.csv")
rng = random.Random(0)


def corrupt(text, rate):
    """Crude ASR error simulation: drop words, or garble characters inside words."""
    out = []
    for w in text.split():
        r = rng.random()
        if r < rate / 2:
            continue                                  # deleted word
        if r < rate and len(w) > 3:
            i = rng.randrange(1, len(w) - 1)
            w = w[:i] + w[i + 1:]                     # dropped letter
        out.append(w)
    return " ".join(out) or text


print("\nAccuracy through the full pipeline (3,080 held-out queries):")
print("  simulated word error rate -> accuracy | answered | accuracy on answered")
sim = {}
for rate in [0.0, 0.05, 0.10, 0.20, 0.30]:
    right = answered = 0
    for text, label in zip(test.text, test.category):
        heard = corrupt(text.replace("?", "").replace(",", "").replace(".", ""), rate)
        u = nlu.understand(heard)
        if u.intent is not None:
            answered += 1
            right += u.intent == label
    n = len(test)
    sim[rate] = {"accuracy_overall": right / n, "answered": answered / n,
                 "accuracy_when_answered": right / max(answered, 1)}
    print(f"  {rate:>5.0%} -> {right / n:.3f} | {answered / n:.3f} | {right / max(answered, 1):.3f}")
(root / "outputs" / "noise_robustness.json").write_text(json.dumps(sim, indent=2))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)

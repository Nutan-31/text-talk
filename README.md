# Speech-to-Text → NLP → Text-to-Speech Pipeline

A voice assistant that listens, works out what the user wants, and answers aloud.
The "understanding" step is a machine-learning intent classifier trained on the
public **Banking77** dataset (customer-support queries, 77 intents).

```
mic / wav ─► Whisper (STT) ─► TF-IDF + Logistic Regression ─► response ─► pyttsx3 (TTS) ─► speaker
                               (intent + confidence)          templates
```

## Project layout

| Path | What it is |
|---|---|
| `src/eda.py` | Step 1: dataset exploration |
| `src/train_models.py` | Step 2: algorithm comparison, final model |
| `src/pipeline.py` | Step 3: the speech pipeline (STT, NLU, response, TTS) |
| `src/responses.json` | Reply for each of the 77 intents (placeholder wording; edit freely) |
| `tests/test_pipeline.py` | Checks for the pipeline logic and noise-robustness experiment |
| `data/` | Banking77 train/test CSVs |
| `outputs/` | Trained model, metrics, plots, logs |

## Run it

```bash
pip install -r requirements.txt
python src/eda.py data outputs
python src/train_models.py data outputs        # ~1.5 min, writes outputs/intent_model.joblib
python tests/test_pipeline.py .

python src/pipeline.py --text "my card has not arrived"      # no audio needed
python src/pipeline.py --wav question.wav                    # audio file
python src/pipeline.py --mic                                 # live voice loop
```

Add `--no-speak` to print instead of speaking, and `--whisper-model tiny.en|base.en|small.en`
to trade speed for accuracy. Whisper downloads its model on first use (internet needed once).
On Linux, pyttsx3 also needs `espeak` (`sudo apt install espeak`). Use the same scikit-learn
version that trained the model, or just re-run `train_models.py` on your machine.

## Findings

### 1. Dataset exploration (`outputs/eda_summary.txt`)

- 10,003 training and 3,080 test queries, 77 intents. No missing values, no duplicates,
  no text shared between train and test (so no leakage).
- Training classes are **imbalanced**: 35 to 187 examples per class (5.3× ratio, mean 130).
  The test set is perfectly balanced (40 per class). Because of this, **macro-F1** is
  reported alongside accuracy.
- Queries are short: median 10 words, mean 12, but with a long tail (max 79; 4% over 30 words).
  Short text favours bag-of-n-gram models.

### 2. Algorithm selection (model chosen by 5-fold CV on the training set; test set used for final reporting)

> Honesty note: model *selection* used cross-validation only. However, the first training run wrapped
> the model in a probability calibrator; after it scored about 0.3 points lower on the test set, the
> final model was switched to plain Logistic Regression (which already outputs probabilities). So the
> test set slightly influenced that final-model choice, and the 0.40 threshold below was also read off a
> test-set table. A stricter protocol would set both on a separate validation split.

| Model | CV accuracy | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| Complement Naive Bayes (word TF-IDF) | 0.770 | 0.758 | 0.795 | 0.790 |
| Linear SVM (word TF-IDF) | 0.880 | 0.878 | 0.894 | 0.894 |
| **Logistic Regression (word + char TF-IDF)** | **0.901** | **0.900** | **0.915** | **0.915** |
| Linear SVM (word + char TF-IDF) | 0.902 | 0.900 | 0.912 | 0.912 |

- **Character n-grams matter**: adding them lifted the SVM by about 2 points. They make the
  model tolerant of typos and of the slightly wrong words a speech recogniser produces.
- Logistic Regression and the SVM are **statistically tied** (the CV difference is smaller
  than the fold-to-fold standard deviation of about 0.002–0.003). Logistic Regression was
  chosen because it gives probabilities directly, which the pipeline needs to decide when
  to say "I'm not sure". The SVM would need an extra calibration step.
- Final model: **91.5% accuracy, 0.915 macro-F1** on the held-out test set, about 1 ms per query.
- Not tried: fine-tuned transformers (published results on Banking77 are in the mid-90s).
  That is a reasonable upgrade if you need a few more points and have a GPU.

### 3. Error analysis

The remaining errors are mostly between **genuinely overlapping intents**, not random mistakes:
`pending_top_up` vs `top_up_failed`, `top_up_failed` vs `top_up_reverted`,
`balance_not_updated_after_bank_transfer` vs `transfer_not_received_by_recipient` / `pending_transfer`,
and `why_verify_identity` vs `unable_to_verify_identity`. See `outputs/top_confusions.png`.

### 4. Confidence threshold (why the assistant can say "I'm not sure")

| Threshold | Queries answered | Accuracy on answered |
|---|---|---|
| none | 100% | 91.5% |
| 0.30 | 97.3% | 92.8% |
| **0.40 (used)** | **94.8%** | **94.2%** |
| 0.50 | 92.0% | 95.1% |
| 0.60 | 88.1% | 96.7% |

Below the threshold the assistant asks the user to rephrase (naming its top two guesses
if it is at least somewhat close) instead of giving a confident wrong answer.
Out-of-domain inputs ("what is the weather in Paris", "play some music") were rejected in testing.

### 5. Robustness to speech-recognition errors (simulated)

Real transcripts contain errors, so the test queries were corrupted by randomly deleting words
and dropping letters, with punctuation removed, then sent through the model and threshold:

| Simulated word error rate | Overall accuracy | Answered | Accuracy when answered |
|---|---|---|---|
| 0% | 89.1% | 94.9% | 93.8% |
| 5% | 87.3% | 93.5% | 93.3% |
| 10% | 84.8% | 92.3% | 91.9% |
| 20% | 80.0% | 90.0% | 88.8% |
| 30% | 74.4% | 85.8% | 86.7% |

Accuracy degrades gradually rather than collapsing. "Overall accuracy" counts a refusal to
answer as a miss, which is why it sits below the 91.5% figure.

## Limitations (read before presenting)

- **Whisper and pyttsx3 were not run end to end where this was built** (the sandbox could not
  download the Whisper model and had no TTS voice). They are standard library calls, but test
  `--wav` and `--mic` on your machine before demoing. All other stages were run and tested with
  stand-in speech components.
- The noise experiment is a crude simulation, not real audio. Real accuracy depends on your
  microphone, accent and background noise. A good extension is to record 30–50 queries yourself
  and measure the real word error rate and intent accuracy.
- The 77 reply templates are generic placeholders and make no claims about any real bank's policy.
- The assistant is single-turn: no dialogue memory, no slot filling (for example, it will not ask
  "which card?"). The pipeline structure leaves room to add this.

## Web frontend

```bash
python -m pip install -r requirements.txt
python src/api.py            # then open http://127.0.0.1:8000
```

- `src/api.py` wraps the pipeline: `POST /ask` (typed text), `POST /ask-audio` (browser recording, needs Whisper),
  `GET /health`. The reply is spoken by the browser, so no server-side text-to-speech is needed.
- `frontend/` is plain HTML, CSS and JavaScript. Restyle `index.html` and `style.css` freely;
  keep the element ids listed in `index.html` and leave `app.js` alone (see `frontend/COPILOT_PROMPT.md`).
- Recording needs a browser with microphone support (Chrome or Edge) on `localhost`.
- `python tests/test_api.py .` runs 20 API checks with a stand-in for Whisper.

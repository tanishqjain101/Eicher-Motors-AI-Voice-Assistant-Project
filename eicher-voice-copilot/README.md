# Eicher Voice Copilot

Hindi-first voice-to-voice Eicher AI Vehicle Copilot POC.

The app accepts a driver audio query, normalizes Hindi/Hinglish vehicle terms,
applies Eicher-only guardrails, optionally serves cached common answers,
retrieves manual context from a local FAISS vector store, and returns text plus a
playable audio reply URL.

## Stack

- Backend: Python, FastAPI
- Model runtime: PyTorch, Hugging Face Transformers
- Main model target: `Qwen/Qwen2.5-Omni-7B`
- Retrieval: FAISS
- Embeddings: `BAAI/bge-m3` through SentenceTransformers
- Frontend: vanilla HTML, CSS, JavaScript

## Setup

Create and activate a Python environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

For Qwen2.5-Omni, make sure Transformers is the supported version:

```bash
pip uninstall -y transformers
pip install transformers==4.52.3
pip install accelerate qwen-omni-utils soundfile librosa
pip install torch torchvision torchaudio
```

Run the backend from the backend folder:

```bash
cd backend
uvicorn app:app --reload
```

The default backend URL is:

```text
http://127.0.0.1:8000
```

If port `8000` is busy, run another port:

```bash
uvicorn app:app --reload --port 8010
```

The frontend tries `8000` first and then `8010`. You can also override it in the
browser console:

```js
localStorage.setItem("EICHER_API_BASE_URL", "http://127.0.0.1:8010")
```

Open the frontend:

```text
frontend/index.html
```

## Manual Ingestion

Put `.txt` or `.pdf` manuals in:

```text
data/manuals/
```

Run ingestion:

```bash
curl -X POST http://127.0.0.1:8000/ingest
```

This writes:

```text
data/vector_store/manuals.faiss
data/vector_store/metadata.json
data/vector_store/config.json
```

## Useful Endpoints

Health:

```bash
curl http://127.0.0.1:8000/health
```

Retrieve:

```bash
curl "http://127.0.0.1:8000/retrieve?query=DEF%20warning&top_k=5"
```

Voice query:

```bash
curl -X POST ^
  -F "audio_file=@sample.wav;type=audio/wav" ^
  http://127.0.0.1:8000/voice-query
```

For local demos without Qwen audio understanding, an optional test field is
available:

```bash
curl -X POST ^
  -F "audio_file=@sample.wav;type=audio/wav" ^
  -F "debug_query_text=Battery light aa rahi hai" ^
  http://127.0.0.1:8000/voice-query
```

## Demo Fallbacks

The project keeps the voice-to-voice architecture intact:

- Qwen2.5-Omni is the target model for audio understanding, text generation, and
  voice output.
- If local Qwen audio understanding cannot run, the backend enters demo mode and
  returns realistic sample responses with `"demo_mode": true`.
- If Qwen audio generation cannot run, the backend writes a short placeholder WAV
  through `save_placeholder_tts()` so the frontend still receives a playable
  `answer_audio_url`.
- TODO comments mark where real Qwen Talker output or production TTS should be
  plugged in.

## Troubleshooting

If you see:

```text
KeyError: qwen2_5_omni
```

the installed Transformers version is wrong. Reinstall the supported version:

```bash
pip uninstall -y transformers
pip install transformers==4.52.3
```

Demo mode supports these executive walkthrough scenarios:

- DEF warning
- Engine overheating
- Battery warning
- Brake pressure warning
- Low pickup / low power
- Non-Eicher rejection, for example `Who won IPL?`

## Guardrails

The assistant only answers Eicher vehicle, service, troubleshooting, and manual
topics. Non-Eicher questions return:

```text
Main sirf Eicher vehicle, service aur manual related sawaalon mein madad kar sakta hoon.
```

If the question is unclear:

```text
Kripya apna sawaal thoda clearly batayein ya vehicle model batayein.
```

If retrieved manuals do not contain the answer:

```text
Iski jaankari mere paas available manual mein nahi hai. Kripya Eicher service support se contact karein.
```

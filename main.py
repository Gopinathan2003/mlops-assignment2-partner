from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import spacy
from typing import Optional
import os
import requests
import uuid
from datetime import datetime
import mimetypes
from io import BytesIO
from gtts import gTTS


# ----------------------
# NER Endpoint (spaCy) - Named Entity Recognition
# ----------------------

app = FastAPI(title="AI Microservice")

nlp: Optional[spacy.language.Language] = None
MODEL_NAME = "en_core_web_sm"

try:
    # Load once at startup for low-latency requests.
    nlp = spacy.load(MODEL_NAME)
except Exception:
    nlp = None

class NERRequest(BaseModel):
    text: str


@app.post("/ner")
async def extract_entities(request: NERRequest):
    if nlp is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "spaCy model is not available. Install it with: "
                "python -m spacy download en_core_web_sm"
            ),
        )

    doc = nlp(request.text)

    entities = [
        {
            "text": ent.text,
            "label": ent.label_,
            "start": ent.start_char,
            "end": ent.end_char
        }
        for ent in doc.ents
    ]
    return {"text": request.text, "entities": entities}

# ----------------------
# Text-to-Speech Endpoint (Hugging Face example)
# ----------------------

HF_API_KEY = os.getenv("HF_API_KEY") # Optional for higher rate limits
# microsoft/speecht5_tts returns HTTP 410 on free Inference API; use a model that is still available
TTS_MODEL = os.getenv("TTS_MODEL", "suno/bark")
TTS_FALLBACK_MODELS = [
    m.strip() for m in os.getenv("TTS_FALLBACK_MODELS", "microsoft/speecht5_tts,facebook/mms-tts-eng").split(",") if m.strip()
]
# Some TTS models expect "inputs", others "text_inputs"
TTS_PAYLOAD_KEYS = ("inputs", "text_inputs")
ENABLE_GTTS_FALLBACK = os.getenv("ENABLE_GTTS_FALLBACK", "true").lower() == "true"
SPEECH_OUTPUT_DIR = os.getenv("SPEECH_OUTPUT_DIR", "speech_outputs")
os.makedirs(SPEECH_OUTPUT_DIR, exist_ok=True)

class TTSRequest(BaseModel):
    text: str
    voice: str = "default" # some model support voice embedding


# Hugging Face Inference API base URLs (router may have different model availability)
HF_INFERENCE_BASES = (
    "https://api-inference.huggingface.co/models",
    "https://router.huggingface.co/hf-inference/models",
)


@app.post("/tts")
async def text_to_speech(request: TTSRequest):
    headers = {"Authorization": f"Bearer {HF_API_KEY}"} if HF_API_KEY else {}

    candidate_models = []
    for model in [TTS_MODEL, *TTS_FALLBACK_MODELS]:
        if model and model not in candidate_models:
            candidate_models.append(model)

    errors = []
    selected_model = None
    audio_bytes = None
    output_extension = "wav"

    for model in candidate_models:
        model_error = None
        for base in HF_INFERENCE_BASES:
            hf_url = f"{base}/{model}"
            for key in TTS_PAYLOAD_KEYS:
                payload = {key: request.text}
                try:
                    r = requests.post(hf_url, headers=headers, json=payload, timeout=60)
                    r.raise_for_status()
                    audio_bytes = r.content
                    selected_model = model
                    output_extension = "wav"
                    break
                except requests.HTTPError as e:
                    status_code = e.response.status_code if e.response is not None else "unknown"
                    model_error = f"{model}: HTTP {status_code}"
                    if status_code == 410:
                        break
                except requests.RequestException as e:
                    model_error = f"{model}: {str(e)}"
            if audio_bytes is not None:
                break
            if model_error and "410" in model_error:
                break
        if model_error:
            errors.append(model_error)
        if audio_bytes is not None:
            break

    if audio_bytes is None or selected_model is None:
        if ENABLE_GTTS_FALLBACK:
            try:
                # gTTS writes directly to file-like object; use BytesIO for in-memory bytes.
                audio_buffer = BytesIO()
                tts = gTTS(text=request.text, lang="en")
                tts.write_to_fp(audio_buffer)
                audio_bytes = audio_buffer.getvalue()
                selected_model = "gtts-fallback"
                output_extension = "mp3"
            except Exception as e:
                errors.append(f"gtts-fallback: {str(e)}")

        if audio_bytes is None or selected_model is None:
            raise HTTPException(
                status_code=502,
                detail=(
                    "TTS upstream failed for all configured models. "
                    f"Attempted: {', '.join(candidate_models)}. "
                    f"Errors: {'; '.join(errors)}. "
                    "Set TTS_MODEL and optionally TTS_FALLBACK_MODELS to valid Hugging Face TTS models, "
                    "or enable gTTS fallback."
                ),
            )

    safe_voice = "".join(c for c in request.voice if c.isalnum() or c in ("-", "_")).strip() or "default"
    file_name = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{safe_voice}_{uuid.uuid4().hex[:8]}.{output_extension}"
    file_path = os.path.join(SPEECH_OUTPUT_DIR, file_name)

    with open(file_path, "wb") as f:
        f.write(audio_bytes)

    return {
        "message": "Speech generated and saved",
        "model": selected_model,
        "voice": request.voice,
        "file_name": file_name,
        "file_path": file_path,
        "download_url": f"/tts/files/{file_name}",
    }


@app.get("/tts/files/{file_name}")
async def get_tts_file(file_name: str):
    file_path = os.path.join(SPEECH_OUTPUT_DIR, file_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio file not found")
    media_type, _ = mimetypes.guess_type(file_path)
    return FileResponse(file_path, media_type=media_type or "application/octet-stream", filename=file_name)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

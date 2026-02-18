from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import spacy
from typing import Optional
import os
import requests
import uuid
from datetime import datetime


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
TTS_MODEL = os.getenv("TTS_MODEL", "microsoft/speecht5_tts")
SPEECH_OUTPUT_DIR = os.getenv("SPEECH_OUTPUT_DIR", "speech_outputs")
os.makedirs(SPEECH_OUTPUT_DIR, exist_ok=True)

class TTSRequest(BaseModel):
    text: str
    voice: str = "default" # some model support voice embedding


@app.post("/tts")
async def text_to_speech(request: TTSRequest):
    hf_url = f"https://api-inference.huggingface.co/models/{TTS_MODEL}"
    headers = {"Authorization": f"Bearer {HF_API_KEY}"} if HF_API_KEY else {}

    payload = {
        "inputs": request.text, # "voice": some models need speaker embedding
    }

    try:
        r = requests.post(hf_url, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        audio_bytes = r.content
    except requests.HTTPError as e:
        status_code = e.response.status_code if e.response is not None else 500
        if status_code == 410:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"TTS failed: model '{TTS_MODEL}' is unavailable (HTTP 410 Gone). "
                    "Set env TTS_MODEL to a currently available Hugging Face TTS model."
                ),
            )
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)}")
    except requests.RequestException as e:
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)}")

    safe_voice = "".join(c for c in request.voice if c.isalnum() or c in ("-", "_")).strip() or "default"
    file_name = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{safe_voice}_{uuid.uuid4().hex[:8]}.wav"
    file_path = os.path.join(SPEECH_OUTPUT_DIR, file_name)

    with open(file_path, "wb") as f:
        f.write(audio_bytes)

    return {
        "message": "Speech generated and saved",
        "model": TTS_MODEL,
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
    return FileResponse(file_path, media_type="audio/wav", filename=file_name)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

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
TTM_MODEL = "microsoft/speecht5_tts"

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
        r = requests.post(hf_url, headers=headers, json=payload)
        r.raise_for_status()
        audio_bytes = r.content
        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=output.wav"
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)} (try local TTS if rate-limited)")
    

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

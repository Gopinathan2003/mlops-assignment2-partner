from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
import spacy
import io
import os
from typing import Optional 


# ----------------------
# NER Endpoint (spaCy) - Named Entity Recognition
# ----------------------

nlp = spacy.load("en_core_web_sm") # or en_core_web_trf

class NERRequest(BaseModel):
    text: str

@app.post("/ner")
async def extract_entities(request: NERRequest):
    doc = nlp(request.text)

    entities = [
        {
            "text": ent.text,
            "label": ent.label,
            "start": ent.start_char,
            "end": ent.end_char
        }
        for ent in doc.ents 
    ]
    return {"text": req.text, "entities": entities}
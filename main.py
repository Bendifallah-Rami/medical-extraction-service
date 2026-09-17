from fastapi import FastAPI, UploadFile, Form
import uuid

app = FastAPI(title="Microservice 1 (MS1) - Extraction")


@app.get("/")
async def root():
    return {"message": "MS1 Extraction Service"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/extract")
async def extract(text: str, request_id: str = None):
    if not request_id:
        request_id = str(uuid.uuid4())
    return {
        "request_id": request_id,
        "data_type": "structured",
        "language": "fr",
        "content": {
            "type": "label",
            "label": "Text",
            "value": text,
            "confidence": 1.0,
            "source": "native"
        }
    }


@app.post("/extract/document")
async def extract_document(file: UploadFile, request_id: str = Form(...)):
    # Placeholder for actual extraction logic
    return {
        "request_id": request_id,
        "data_type": "structured",
        "language": "fr",
        "content": {
            "type": "label",
            "label": "FileName",
            "value": file.filename,
            "confidence": 1.0,
            "source": "native"
        }
    }
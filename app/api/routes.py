from fastapi import APIRouter, UploadFile, Form
import uuid

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.post("/extract")
async def extract(text: str, request_id: str | None = None):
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


@router.post("/extract/document")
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

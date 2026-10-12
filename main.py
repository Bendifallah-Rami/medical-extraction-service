import logging
from fastapi import FastAPI
from app.api.errors import ExtractionError, extraction_error_handler
from app.api.routes import router as api_router

# Silence noisy low-level bytecode parser logs to prevent token dumps
logging.getLogger("pdfminer").setLevel(logging.WARNING)

app = FastAPI(title="Microservice 1 (MS1) - Extraction")

# Register the custom exception handler for structured error envelopes
app.add_exception_handler(ExtractionError, extraction_error_handler)  # type: ignore[arg-type]


@app.get("/")
async def root():
    return {"message": "MS1 Extraction Service"}


app.include_router(api_router)
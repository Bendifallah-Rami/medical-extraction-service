from fastapi import FastAPI
from app.api.routes import router as api_router

app = FastAPI(title="Microservice 1 (MS1) - Extraction")


@app.get("/")
async def root():
    return {"message": "MS1 Extraction Service"}


app.include_router(api_router)
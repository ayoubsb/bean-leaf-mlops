import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from app.model import LeafModel
from app.preprocess import MAX_BYTES, InvalidImage

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
PAGE = Path(__file__).parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model = LeafModel(MODEL_DIR)
    except Exception:
        logging.exception("Could not load the model from %s", MODEL_DIR)
        app.state.model = None
    yield


app = FastAPI(title="Bean leaf disease classifier", lifespan=lifespan)


def get_model(request: Request) -> LeafModel:
    if request.app.state.model is None:
        raise HTTPException(503, "The model is not loaded.")
    return request.app.state.model


@app.exception_handler(InvalidImage)
async def invalid_image(_: Request, error: InvalidImage):
    return JSONResponse({"detail": error.message}, status_code=error.status)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, __: RequestValidationError):
    message = "No image received. Send a JPEG or PNG in the 'file' form field."
    return JSONResponse({"detail": message}, status_code=422)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(PAGE)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": get_model(request).card["model_version"]}


@app.get("/model-card")
def model_card(request: Request):
    return get_model(request).card


@app.post("/predict")
def predict(request: Request, file: UploadFile = File(...)):
    model = get_model(request)
    return model.predict(file.file.read(MAX_BYTES + 1))

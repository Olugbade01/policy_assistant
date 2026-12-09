"""FastAPI service exposing GET /health and POST /ask (see API_CONTRACT.md)."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import config
from .rag import LLMError, PolicyAssistant

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("policy_assistant")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["assistant"] = PolicyAssistant()  # builds the index once at startup
    yield
    state.clear()


app = FastAPI(title="Kestrel Nova Policy Q&A Assistant", lifespan=lifespan)


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return error(422, "Request body must be JSON with a 'question' string.")


@app.exception_handler(StarletteHTTPException)
async def http_handler(request: Request, exc: StarletteHTTPException):
    return error(exc.status_code, str(exc.detail))


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    log.exception("Unhandled error")
    return error(500, "Internal server error.")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ask")
async def ask(request: Request):
    try:
        body = await request.json()
    except Exception:
        return error(422, "Request body must be valid JSON.")
    if not isinstance(body, dict) or "question" not in body:
        return error(422, "Field 'question' is required.")
    question = body["question"]
    if not isinstance(question, str):
        return error(422, "Field 'question' must be a string.")
    if not question.strip():
        return error(422, "Field 'question' must not be empty.")
    if len(question) > 1000:
        return error(422, "Field 'question' must be at most 1000 characters.")

    try:
        return await run_in_threadpool(state["assistant"].ask, question)
    except LLMError as exc:
        log.error("LLM failure: %s", exc)
        return error(500, "The language model provider is unavailable. Please try again.")


def run():
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=config.PORT)


if __name__ == "__main__":
    run()

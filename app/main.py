"""FastAPI service exposing GET /health and POST /ask (see API_CONTRACT.md)."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import config
from .models import AskRequest, AskResponse, ErrorResponse, HealthResponse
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


def validation_message(exc: RequestValidationError) -> str:
    """Turn Pydantic's error list into one short message for the contract's error body."""
    for err in exc.errors():
        kind, loc = err.get("type", ""), tuple(err.get("loc", ()))
        if kind == "json_invalid":
            return "Request body must be valid JSON."
        if loc[-1:] != ("question",):
            return "Request body must be a JSON object with a 'question' field."
        if kind == "missing":
            return "Field 'question' is required."
        if kind == "string_type":
            return "Field 'question' must be a string."
        if kind == "string_too_long":
            return "Field 'question' must be at most 1000 characters."
        if kind in ("string_too_short", "value_error"):
            return "Field 'question' must not be empty."
    return "Invalid request."


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return error(422, validation_message(exc))


@app.exception_handler(StarletteHTTPException)
async def http_handler(request: Request, exc: StarletteHTTPException):
    return error(exc.status_code, str(exc.detail))


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    log.exception("Unhandled error")
    return error(500, "Internal server error.")


@app.get("/health", response_model=HealthResponse)
async def health():
    return {"status": "ok"}


@app.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question about company policy",
    description="Answers using only the policy documents, with word-for-word citations. "
    "If the documents do not contain the answer, returns answered=false and no citations.",
    responses={
        422: {"model": ErrorResponse, "description": "question missing, empty, not a string, or too long"},
        500: {"model": ErrorResponse, "description": "internal failure, e.g. the model provider is unavailable"},
    },
)
async def ask(body: AskRequest):
    try:
        return await run_in_threadpool(state["assistant"].ask, body.question)
    except LLMError as exc:
        log.error("LLM failure: %s", exc)
        return error(500, "The language model provider is unavailable. Please try again.")


def run():
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=config.PORT)


if __name__ == "__main__":
    run()

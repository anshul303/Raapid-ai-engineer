import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src import config
from src.pipeline import RagPipeline
from src.schema import QueryResponse

logger = logging.getLogger("raapid_rag")

_pipeline: RagPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    _pipeline = RagPipeline()
    yield


app = FastAPI(title="RAAPID Grounded RAG Micro-Service", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str


_STATUS_HTTP_CODE = {
    "answered": 200,
    "partially_answered": 200,
    "refused_insufficient_context": 200,
    "refused_out_of_scope": 200,
    "error_invalid_output": 502,
    "error_llm_unavailable": 503,
}


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "corpus_chunks": len(_pipeline.vector_store.chunks) if _pipeline else 0,
        "llm_backend": config.resolve_provider(),
        "llm_model": config.active_model(),
    }


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if _pipeline is None:
        return JSONResponse(status_code=503, content={"detail": "Pipeline not initialized"})

    if not request.query or not request.query.strip():
        return JSONResponse(status_code=400, content={"detail": "query must not be empty"})

    try:
        result = _pipeline.answer_query(request.query)
    except Exception:
        # Last-resort guardrail: never leak a stack trace to the API consumer.
        # The query text is deliberately not logged: against real charts it
        # would carry PHI into general-purpose logs.
        logger.exception("Unhandled error answering query (len=%d)", len(request.query))
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal error while answering the query. See server logs."},
        )

    return JSONResponse(status_code=_STATUS_HTTP_CODE[result.status], content=result.model_dump())

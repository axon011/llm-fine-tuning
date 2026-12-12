"""FastAPI app. `uvicorn api.main:app` loads the adapter named by JDX_ADAPTER_PATH on first use."""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from api.schemas import ExtractRequest, ExtractResponse, HealthResponse
from api.service import ExtractionFailed, Extractor, extract


def create_app(extractor: Extractor | None = None) -> FastAPI:
    """Build the app. Tests pass a fake extractor; production passes nothing and the real model
    is loaded lazily on the first /extract call, so /health answers while it loads."""
    app = FastAPI(title="Job-ad extractor", version="1.0")
    state = {"extractor": extractor}

    def get_extractor() -> Extractor:
        if state["extractor"] is None:
            from api.hf_extractor import HFExtractor

            try:
                state["extractor"] = HFExtractor()
            except RuntimeError as e:
                raise HTTPException(status_code=503, detail=str(e)) from e
        return state["extractor"]

    @app.get("/health", response_model=HealthResponse)
    def health():
        ex = state["extractor"]
        return HealthResponse(status="ok", model_loaded=ex is not None,
                              adapter=getattr(ex, "adapter", None))

    @app.post("/extract", response_model=ExtractResponse,
              responses={422: {"description": "Model output was not valid after one retry"}})
    def post_extract(req: ExtractRequest):
        ex = get_extractor()
        try:
            extraction, attempts = extract(ex, req.text)
        except ExtractionFailed as e:
            return JSONResponse(status_code=422, content={
                "detail": "The model did not return a valid extraction after one retry.",
                "reason": e.reason,
                "raw_output": e.raw_output,
            })
        return ExtractResponse(extraction=extraction, attempts=attempts)

    return app


app = create_app()

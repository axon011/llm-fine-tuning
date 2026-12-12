"""Pydantic models for the API. The output model is the nine-field schema from jdx/schema.py."""

from typing import Literal

from pydantic import BaseModel, Field

MAX_AD_CHARS = 20_000  # the model was trained on ads up to ~4,500 chars; longer input is cut off anyway


class ExtractRequest(BaseModel):
    text: str = Field(min_length=20, max_length=MAX_AD_CHARS, description="Text of one job ad")


class Extraction(BaseModel):
    """The nine fields. work_model and seniority accept only the vocabularies used in training."""

    title: str
    company: str
    location: str
    work_model: Literal["remote", "hybrid", "on-site", "flexible", ""]
    seniority: Literal["entry-level", "mid-level", "senior", ""]
    required_skills: list[str]
    nice_to_have: list[str]
    salary: str
    language: str


class ExtractResponse(BaseModel):
    extraction: Extraction
    attempts: int = Field(description="1 if the first output was valid, 2 if the retry was needed")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    adapter: str | None

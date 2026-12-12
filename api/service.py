"""The extraction logic, with the model hidden behind a small interface so tests can use a fake."""

from typing import Protocol

from pydantic import ValidationError

from api.schemas import Extraction
from jdx.parsing import parse_lenient


class Extractor(Protocol):
    """Anything that turns ad text into raw model text. `retry=True` is the second attempt."""

    adapter: str | None

    def generate(self, jd_text: str, *, retry: bool = False) -> str: ...


class ExtractionFailed(Exception):
    """Both attempts gave output that is not a valid Extraction. Carries the raw text of the last one."""

    def __init__(self, raw_output: str, reason: str):
        super().__init__(reason)
        self.raw_output = raw_output
        self.reason = reason


def validate(raw: str) -> Extraction:
    """Raw model text -> Extraction. Raises ValueError (including pydantic's) when it is not valid."""
    obj = parse_lenient(raw)
    if obj is None:
        raise ValueError("no JSON object found in the output")
    try:
        return Extraction.model_validate(obj, strict=True)
    except ValidationError as e:
        raise ValueError(str(e)) from e


def extract(extractor: Extractor, jd_text: str) -> tuple[Extraction, int]:
    """Run the model; if the output is not valid, run it once more; then give up.

    Greedy decoding gives the same text every time, so the retry sets retry=True and the real
    extractor samples (temperature 0.3) on that attempt. Returns (extraction, attempts used).
    """
    raw = extractor.generate(jd_text)
    try:
        return validate(raw), 1
    except ValueError:
        pass
    raw = extractor.generate(jd_text, retry=True)
    try:
        return validate(raw), 2
    except ValueError as e:
        raise ExtractionFailed(raw, str(e)) from e

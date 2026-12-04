"""Request/response formats (Pydantic)."""

from uuid import UUID

from pydantic import BaseModel


class AudioUploadResponse(BaseModel):
    audio_id: UUID
    filename: str
    duration_seconds: float | None = None
    file_hash: str


class LayerResultOut(BaseModel):
    layer_name: str
    score: float | None = None
    passed: bool | None = None


class AnalysisResponse(BaseModel):
    analysis_id: UUID
    status: str
    risk_score: float | None = None
    risk_band: str | None = None
    layers: list[LayerResultOut] = []

"""PhonoGuard API — Phase 1 starter.

Chalane ka tareeka (backend/ folder se):
    uvicorn app.main:app --reload

API docs (Swagger): http://127.0.0.1:8000/docs
"""

import os
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from . import models, schemas
from .audio import prepare_audio, sha256_of_file
from .audio_pipeline import run_pipeline
from .physics_layers import run_physics_layers
from .ml_layers import run_ml_layers
from .risk_engine import run_full_analysis
from .fir_report import build_fir_report
from .database import Base, engine, get_db

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="PhonoGuard API", version="0.1.0")


@app.on_event("startup")
def create_tables():
    # Pehli baar chalte hi saare tables bana deta hai
    # (schema.sql se bhi bana sakte ho — dono mein se ek kaafi hai).
    Base.metadata.create_all(bind=engine)


@app.get("/health")
def health():
    return {"status": "ok", "service": "phonoguard-api"}


@app.post("/api/v1/audio/upload", response_model=schemas.AudioUploadResponse)
async def upload_audio(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Audio file upload karo (mp3 / wav / m4a).

    File save hoti hai, uska SHA-256 hash banta hai, 16kHz mono wav
    mein convert hoti hai, aur database mein ek row banti hai.
    """
    file_id = uuid.uuid4()
    raw_path = UPLOAD_DIR / f"{file_id}_{file.filename}"
    with open(raw_path, "wb") as f:
        f.write(await file.read())

    file_hash = sha256_of_file(str(raw_path))
    clean_path = UPLOAD_DIR / f"{file_id}_16k.wav"
    info = prepare_audio(str(raw_path), str(clean_path))

    row = models.AudioFile(
        filename=file.filename,
        file_path=str(clean_path),
        file_hash=file_hash,
        duration_seconds=info["duration_seconds"],
        sample_rate=info["sample_rate"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return schemas.AudioUploadResponse(
        audio_id=row.id,
        filename=row.filename,
        duration_seconds=row.duration_seconds,
        file_hash=row.file_hash,
    )


@app.post("/api/v1/analysis/{audio_id}", response_model=schemas.AnalysisResponse)
def start_analysis(audio_id: uuid.UUID, db: Session = Depends(get_db)):
    """Ek audio file ki analysis shuru karo.

    TODO Phase 3/4: yahan 11 layers chalenge aur layer_results
    table mein har layer ka result save hoga. Abhi sirf analysis
    row banti hai — layers aane ke baad risk_score/risk_band bharenge.
    """
    audio = (
        db.query(models.AudioFile)
        .filter(models.AudioFile.id == audio_id)
        .first()
    )
    if not audio:
        raise HTTPException(status_code=404, detail="Audio not found")

    analysis = models.Analysis(audio_id=audio.id, status="processing")
    db.add(analysis)
    db.commit()
    db.refresh(analysis)

    # Placeholder: layers abhi nahi chalte, isliye turant complete.
    analysis.status = "completed"
    analysis.completed_at = datetime.utcnow()
    db.commit()
    db.refresh(analysis)

    return schemas.AnalysisResponse(
        analysis_id=analysis.id,
        status=analysis.status,
        risk_score=analysis.risk_score,
        risk_band=analysis.risk_band,
        layers=[],
    )


@app.get("/api/v1/analysis/{analysis_id}", response_model=schemas.AnalysisResponse)
def get_analysis(analysis_id: uuid.UUID, db: Session = Depends(get_db)):
    """Ek analysis aur uske layer results dekho."""
    analysis = (
        db.query(models.Analysis)
        .filter(models.Analysis.id == analysis_id)
        .first()
    )
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    layers = (
        db.query(models.LayerResult)
        .filter(models.LayerResult.analysis_id == analysis.id)
        .all()
    )
    return schemas.AnalysisResponse(
        analysis_id=analysis.id,
        status=analysis.status,
        risk_score=analysis.risk_score,
        risk_band=analysis.risk_band,
        layers=[
            schemas.LayerResultOut(
                layer_name=lr.layer_name, score=lr.score, passed=lr.passed
            )
            for lr in layers
        ],
    )


@app.post("/api/v1/audio/{audio_id}/pipeline")
def run_audio_pipeline(audio_id: uuid.UUID, db: Session = Depends(get_db)):
    """Phase 2: ek uploaded audio par noise reduction + spectrogram."""
    audio = db.query(models.AudioFile).filter(
        models.AudioFile.id == audio_id).first()
    if not audio:
        raise HTTPException(status_code=404, detail="Audio not found")
    return run_pipeline(audio.file_path, out_dir=str(UPLOAD_DIR))


@app.post("/api/v1/audio/{audio_id}/physics")
def run_physics(audio_id: uuid.UUID, db: Session = Depends(get_db)):
    """Phase 3: ek uploaded audio par 8 physics layers."""
    audio = db.query(models.AudioFile).filter(
        models.AudioFile.id == audio_id).first()
    if not audio:
        raise HTTPException(status_code=404, detail="Audio not found")
    return run_physics_layers(audio.file_path)


@app.post("/api/v1/audio/{audio_id}/ml")
def run_ml(audio_id: uuid.UUID, db: Session = Depends(get_db)):
    """Phase 4: ek uploaded audio par 3 ML layers."""
    audio = db.query(models.AudioFile).filter(
        models.AudioFile.id == audio_id).first()
    if not audio:
        raise HTTPException(status_code=404, detail="Audio not found")
    return run_ml_layers(audio.file_path)


@app.post("/api/v1/audio/{audio_id}/risk")
def run_risk(audio_id: uuid.UUID, db: Session = Depends(get_db)):
    """Phase 5: ek uploaded audio par 11 layers + risk band."""
    audio = db.query(models.AudioFile).filter(
        models.AudioFile.id == audio_id).first()
    if not audio:
        raise HTTPException(status_code=404, detail="Audio not found")
    return run_full_analysis(audio.file_path)


@app.post("/api/v1/audio/{audio_id}/fir-report")
def fir_report_endpoint(audio_id: uuid.UUID,
                        db: Session = Depends(get_db)):
    """Phase 5: ek uploaded audio ki FIR-style PDF report."""
    audio = db.query(models.AudioFile).filter(
        models.AudioFile.id == audio_id).first()
    if not audio:
        raise HTTPException(status_code=404, detail="Audio not found")
    result = run_full_analysis(audio.file_path)
    meta = {
        "filename": audio.filename,
        "audio_id": str(audio.id),
        "file_hash": audio.file_hash,
        "duration_seconds": audio.duration_seconds,
    }
    out_path = str(UPLOAD_DIR / f"{audio.id}_fir_report.pdf")
    build_fir_report(result, meta, out_path)
    return FileResponse(out_path, media_type="application/pdf",
                        filename=f"phonoguard-fir-report-{audio.id}.pdf")

-- PhonoGuard database schema (PostgreSQL)
-- Chalaane ka tareeka: psql -U postgres -d phonoguard -f schema.sql

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Users: app chalane wale log (admin / investigator / user)
CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(100) NOT NULL,
    email VARCHAR(150) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(20) NOT NULL DEFAULT 'user',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Audio files: upload ki hui har audio file
CREATE TABLE IF NOT EXISTS audio_files (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES users(id),
    filename VARCHAR(255) NOT NULL,
    file_path VARCHAR(500) NOT NULL,
    file_hash CHAR(64) NOT NULL,
    duration_seconds FLOAT,
    sample_rate INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Analyses: ek audio file ki ek jaanch
CREATE TABLE IF NOT EXISTS analyses (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    audio_id UUID NOT NULL REFERENCES audio_files(id),
    user_id UUID REFERENCES users(id),
    status VARCHAR(20) NOT NULL DEFAULT 'pending',
    risk_score FLOAT,
    risk_band VARCHAR(20),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);

-- Layer results: 11 layers mein se har layer ka ek result
CREATE TABLE IF NOT EXISTS layer_results (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_id UUID NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    layer_name VARCHAR(50) NOT NULL,
    score FLOAT,
    passed BOOLEAN,
    details JSONB,
    UNIQUE (analysis_id, layer_name)
);

-- Evidence: FIR-style report ke saath jodi hui files
CREATE TABLE IF NOT EXISTS evidence (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_id UUID NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    user_id UUID REFERENCES users(id),
    file_path VARCHAR(500) NOT NULL,
    file_hash CHAR(64) NOT NULL,
    evidence_type VARCHAR(50) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- FIR-style reports: incident details se bani structured report
-- (Ye official FIR nahi hai — complaint mein madad karne wali report hai.)
CREATE TABLE IF NOT EXISTS fir_reports (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_id UUID NOT NULL REFERENCES analyses(id),
    user_id UUID REFERENCES users(id),
    incident_details JSONB NOT NULL,
    summary TEXT,
    pdf_path VARCHAR(500),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_audio_files_user ON audio_files(user_id);
CREATE INDEX IF NOT EXISTS idx_analyses_audio ON analyses(audio_id);
CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_id);
CREATE INDEX IF NOT EXISTS idx_layer_results_analysis ON layer_results(analysis_id);
CREATE INDEX IF NOT EXISTS idx_evidence_analysis ON evidence(analysis_id);
CREATE INDEX IF NOT EXISTS idx_fir_reports_analysis ON fir_reports(analysis_id);

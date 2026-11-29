CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS tracks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    youtube_id VARCHAR(20) UNIQUE NOT NULL,
    title TEXT NOT NULL,
    channel_name TEXT,
    duration_sec INTEGER,
    bpm NUMERIC(5,2),
    musical_key VARCHAR(10),
    energy_score NUMERIC(4,3),
    thumbnail_url TEXT,
    embedding vector(512),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS tracks_embedding_hnsw_idx
    ON tracks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS tracks_bpm_idx ON tracks (bpm);
CREATE INDEX IF NOT EXISTS tracks_key_idx ON tracks (musical_key);

CREATE TABLE IF NOT EXISTS dj_sets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    youtube_id VARCHAR(20) UNIQUE NOT NULL,
    title TEXT NOT NULL,
    channel_name TEXT,
    duration_sec INTEGER,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS set_segments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    set_id UUID REFERENCES dj_sets(id) ON DELETE CASCADE,
    start_sec INTEGER NOT NULL,
    end_sec INTEGER NOT NULL,
    bpm NUMERIC(5,2),
    musical_key VARCHAR(10),
    embedding vector(512)
);

CREATE TABLE IF NOT EXISTS user_library (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    track_id UUID REFERENCES tracks(id) ON DELETE CASCADE,
    list_type VARCHAR(20) NOT NULL CHECK (list_type IN ('collection', 'dig_later', 'history')),
    notes TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(track_id, list_type)
);

import os
import tempfile
from typing import Literal, Optional
import librosa
import yt_dlp
import psycopg2
from psycopg2.extras import RealDictCursor
from pgvector.psycopg2 import register_vector
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from audio_analyzer import download_and_analyze_youtube, extract_features_from_array, _build_ydl_opts
from auth import get_current_user

load_dotenv()

app = FastAPI(title="SOUND DIGGER BEAT // SDB Audio Telemetry API")

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024
DEFAULT_ALLOWED_ORIGINS = "https://gregarious-sherbet-9eee0d.netlify.app,http://localhost:3000,http://localhost:5173"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def healthcheck():
    return {
        "status": "ok",
        "service": "SOUND DIGGER BEAT // SDB Audio Telemetry API",
        "version": "1.0.0",
    }


@app.get("/api/health")
def api_healthcheck():
    return healthcheck()


def _safe_upload_filename(filename: str | None, fallback: str) -> str:
    """Evita rutas enviadas por el cliente al crear archivos temporales."""
    name = os.path.basename(filename or "").strip()
    return name or fallback


async def _read_upload_with_limit(file: UploadFile) -> bytes:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"El archivo supera el límite de {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")
    return content


def get_db():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("Falta la variable de entorno DATABASE_URL en Railway.")
    if "sslmode=" not in db_url:
        sep = "&" if "?" in db_url else "?"
        db_url = f"{db_url}{sep}sslmode=require"
    conn = psycopg2.connect(db_url, cursor_factory=RealDictCursor)
    register_vector(conn)
    return conn


def get_compatible_camelot_keys(key: str) -> list[str]:
    """Devuelve las 4 claves armónicamente compatibles en la Rueda Camelot."""
    if not key or len(key) < 2:
        return [key]
    try:
        num = int(key[:-1])
        letter = key[-1].upper()
        prev_num = 12 if num == 1 else num - 1
        next_num = 1 if num == 12 else num + 1
        opposite_letter = "B" if letter == "A" else "A"
        return [
            f"{num}{letter}",
            f"{prev_num}{letter}",
            f"{next_num}{letter}",
            f"{num}{opposite_letter}",
        ]
    except ValueError:
        return [key]


class SearchRequest(BaseModel):
    youtube_url: str
    limit: int = Field(default=24, ge=1, le=100)
    bpm_tolerance: Optional[float] = Field(default=None, ge=0, le=50)
    match_key: bool = False


class LibraryAction(BaseModel):
    track_id: str
    list_type: Literal["collection", "dig_later", "history"]
    notes: Optional[str] = None


class BatchIndexRequest(BaseModel):
    playlist_url: str
    max_tracks: int = Field(default=30, ge=1, le=100)


def run_background_indexing(playlist_url: str, max_tracks: int):
    from indexer import index_playlist_or_channel
    index_playlist_or_channel(playlist_url, max_tracks=max_tracks)


@app.get("/api/stats")
def get_catalog_stats():
    from indexer import INDEXER_STATUS
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS total_tracks FROM tracks")
    tracks_count = cur.fetchone()["total_tracks"]
    cur.execute("SELECT COUNT(*) AS total_sets FROM dj_sets")
    sets_count = cur.fetchone()["total_sets"]
    cur.close()
    conn.close()
    return {
        "tracks_indexed": tracks_count,
        "sets_analyzed": sets_count,
        "indexer": INDEXER_STATUS,
    }


@app.post("/api/index-playlist")
def trigger_playlist_index(req: BatchIndexRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(run_background_indexing, req.playlist_url, req.max_tracks)
    return {
        "status": "indexing_started",
        "message": f"Indexando hasta {req.max_tracks} tracks en segundo plano."
    }


@app.post("/api/dig")
def dig_similar_tracks(req: SearchRequest):
    conn = get_db()
    cur = conn.cursor()
    try:
        track_data = download_and_analyze_youtube(req.youtube_url)

        cur.execute(
            """
            INSERT INTO tracks (
                youtube_id, title, channel_name, duration_sec,
                bpm, musical_key, energy_score, thumbnail_url, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (youtube_id) DO UPDATE SET title = EXCLUDED.title
            RETURNING id, youtube_id, title, channel_name, bpm, musical_key, energy_score, thumbnail_url
            """,
            (
                track_data["youtube_id"],
                track_data["title"],
                track_data["channel_name"],
                track_data["duration_sec"],
                track_data["bpm"],
                track_data["musical_key"],
                track_data["energy_score"],
                track_data["thumbnail_url"],
                track_data["embedding"],
            ),
        )
        seed_track = cur.fetchone()
        conn.commit()

        filters = ["youtube_id != %s"]
        params = [track_data["embedding"], track_data["youtube_id"]]

        if req.bpm_tolerance is not None:
            filters.append("bpm BETWEEN %s AND %s")
            params.extend([
                track_data["bpm"] - req.bpm_tolerance,
                track_data["bpm"] + req.bpm_tolerance,
            ])

        if req.match_key:
            compatible_keys = get_compatible_camelot_keys(track_data["musical_key"])
            filters.append("musical_key = ANY(%s)")
            params.append(compatible_keys)

        params.extend([track_data["embedding"], req.limit])
        where_clause = " AND ".join(filters)

        query = f"""
            SELECT
                id, youtube_id, title, channel_name, duration_sec,
                bpm, musical_key, energy_score, thumbnail_url,
                ROUND((1 - (embedding <=> %s::vector))::numeric * 100, 1) AS similarity_pct
            FROM tracks
            WHERE {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        cur.execute(query, params)
        results = cur.fetchall()
        fallback_used = False

        if len(results) == 0:
            cur.execute(
                """
                SELECT
                    id, youtube_id, title, channel_name, duration_sec,
                    bpm, musical_key, energy_score, thumbnail_url,
                    ROUND((1 - (embedding <=> %s::vector))::numeric * 100, 1) AS similarity_pct
                FROM tracks
                WHERE youtube_id != %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (track_data["embedding"], track_data["youtube_id"], track_data["embedding"], req.limit),
            )
            results = cur.fetchall()
            if len(results) > 0:
                fallback_used = True

        return {"seed": seed_track, "results": results, "fallback_used": fallback_used}
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        cur.close()
        conn.close()


@app.post("/api/dig-audio")
async def dig_from_uploaded_audio(
    file: UploadFile = File(...),
    bpm_tolerance: Optional[float] = Query(default=5.0, ge=0, le=50),
    match_key: bool = False,
    limit: int = Query(default=24, ge=1, le=100),
):
    conn = get_db()
    cur = conn.cursor()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            safe_name = _safe_upload_filename(file.filename, "sample.wav")
            temp_path = os.path.join(tmpdir, safe_name)
            content = await _read_upload_with_limit(file)
            with open(temp_path, "wb") as f:
                f.write(content)

            y, sr = librosa.load(temp_path, sr=22050, duration=45, mono=True)
            feats = extract_features_from_array(y, sr)

            filters = ["1=1"]
            params = [feats["embedding"]]

            if bpm_tolerance is not None:
                filters.append("bpm BETWEEN %s AND %s")
                params.extend([feats["bpm"] - bpm_tolerance, feats["bpm"] + bpm_tolerance])

            if match_key:
                compatible_keys = get_compatible_camelot_keys(feats["musical_key"])
                filters.append("musical_key = ANY(%s)")
                params.append(compatible_keys)

            params.extend([feats["embedding"], limit])
            where_clause = " AND ".join(filters)

            query = f"""
                SELECT
                    id, youtube_id, title, channel_name, duration_sec,
                    bpm, musical_key, energy_score, thumbnail_url,
                    ROUND((1 - (embedding <=> %s::vector))::numeric * 100, 1) AS similarity_pct
                FROM tracks
                WHERE {where_clause}
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """
            cur.execute(query, params)
            results = cur.fetchall()
            fallback_used = False

            if len(results) == 0:
                cur.execute(
                    """
                    SELECT
                        id, youtube_id, title, channel_name, duration_sec,
                        bpm, musical_key, energy_score, thumbnail_url,
                        ROUND((1 - (embedding <=> %s::vector))::numeric * 100, 1) AS similarity_pct
                    FROM tracks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (feats["embedding"], feats["embedding"], limit),
                )
                results = cur.fetchall()
                if len(results) > 0:
                    fallback_used = True

            return {
                "seed": {
                    "id": "local-audio",
                    "youtube_id": "",
                    "title": f"Audio Capture: {file.filename}",
                    "channel_name": "Local / Mic Input",
                    "bpm": feats["bpm"],
                    "musical_key": feats["musical_key"],
                    "energy_score": feats["energy_score"],
                    "thumbnail_url": "https://placehold.co/400x225/14171D/FF8000?text=AUDIO+CAPTURE"
                },
                "results": results,
                "fallback_used": fallback_used,
            }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        cur.close()
        conn.close()


@app.post("/api/analyze-set")
def analyze_dj_set(youtube_url: str, segment_sec: int = 180, max_segments: int = 12):
    conn = get_db()
    cur = conn.cursor()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_template = os.path.join(tmpdir, "%(id)s.%(ext)s")
            ydl_opts = _build_ydl_opts(out_template=out_template)
            ydl_opts["postprocessors"] = [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "96",
            }]
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(youtube_url, download=True)
                if "entries" in info and info["entries"]:
                    info = info["entries"][0]
                video_id = info["id"]
                wav_path = os.path.join(tmpdir, f"{video_id}.wav")
                if not os.path.exists(wav_path):
                    files = [f for f in os.listdir(tmpdir) if f.endswith(".wav")]
                    if not files:
                        raise RuntimeError("No se pudo extraer el audio WAV del DJ Set.")
                    wav_path = os.path.join(tmpdir, files[0])
                duration = int(info.get("duration") or 0)

                effective_step = max(
                    segment_sec,
                    (duration // max_segments) if duration > (segment_sec * max_segments) else segment_sec
                )

                cur.execute(
                    """
                    INSERT INTO dj_sets (youtube_id, title, channel_name, duration_sec)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (youtube_id) DO UPDATE SET title = EXCLUDED.title
                    RETURNING id
                    """,
                    (video_id, info.get("title"), info.get("uploader"), duration),
                )
                set_id = cur.fetchone()["id"]
                cur.execute("DELETE FROM set_segments WHERE set_id = %s", (set_id,))

                segments_output = []
                for start in range(0, duration, effective_step):
                    if len(segments_output) >= max_segments:
                        break
                    end = min(start + effective_step, duration)
                    if (end - start) < 30:
                        break

                    mid_offset = start + ((end - start) // 4)
                    y, sr = librosa.load(wav_path, sr=22050, offset=mid_offset, duration=35, mono=True)
                    feats = extract_features_from_array(y, sr)
                    del y

                    cur.execute(
                        """
                        INSERT INTO set_segments (set_id, start_sec, end_sec, bpm, musical_key, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (set_id, start, end, feats["bpm"], feats["musical_key"], feats["embedding"]),
                    )

                    cur.execute(
                        """
                        SELECT id, youtube_id, title, channel_name, bpm, musical_key, thumbnail_url,
                               ROUND((1 - (embedding <=> %s::vector))::numeric * 100, 1) AS similarity_pct
                        FROM tracks
                        WHERE youtube_id != %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT 3
                        """,
                        (feats["embedding"], video_id, feats["embedding"]),
                    )
                    matches = cur.fetchall()

                    segments_output.append({
                        "start_sec": start,
                        "end_sec": end,
                        "bpm": feats["bpm"],
                        "musical_key": feats["musical_key"],
                        "top_matches": matches,
                    })

                conn.commit()
                return {
                    "set_id": set_id,
                    "youtube_id": video_id,
                    "title": info.get("title"),
                    "segments": segments_output,
                }
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        cur.close()
        conn.close()


@app.post("/api/analyze-set-file")
async def analyze_dj_set_file(
    file: UploadFile = File(...),
    segment_sec: int = Query(default=180, ge=30, le=1800),
    max_segments: int = Query(default=12, ge=1, le=40),
):
    conn = get_db()
    cur = conn.cursor()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            safe_name = _safe_upload_filename(file.filename, "dj_set.mp3")
            temp_path = os.path.join(tmpdir, safe_name)
            content = await _read_upload_with_limit(file)
            with open(temp_path, "wb") as f:
                f.write(content)

            duration = int(librosa.get_duration(path=temp_path))
            effective_step = max(
                segment_sec,
                (duration // max_segments) if duration > (segment_sec * max_segments) else segment_sec
            )

            segments_output = []
            for start in range(0, duration, effective_step):
                if len(segments_output) >= max_segments:
                    break
                end = min(start + effective_step, duration)
                if (end - start) < 20:
                    break

                mid_offset = start + ((end - start) // 4)
                y, sr = librosa.load(temp_path, sr=22050, offset=mid_offset, duration=35, mono=True)
                feats = extract_features_from_array(y, sr)
                del y

                cur.execute(
                    """
                    SELECT id, youtube_id, title, channel_name, bpm, musical_key, thumbnail_url,
                           ROUND((1 - (embedding <=> %s::vector))::numeric * 100, 1) AS similarity_pct
                    FROM tracks
                    ORDER BY embedding <=> %s::vector
                    LIMIT 3
                    """,
                    (feats["embedding"], feats["embedding"]),
                )
                matches = cur.fetchall()

                segments_output.append({
                    "start_sec": start,
                    "end_sec": end,
                    "bpm": feats["bpm"],
                    "musical_key": feats["musical_key"],
                    "top_matches": matches,
                })

            return {
                "set_id": "local-set",
                "youtube_id": "",
                "title": f"Local DJ Set: {file.filename}",
                "segments": segments_output,
            }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        cur.close()
        conn.close()


@app.post("/api/library")
def save_to_library(action: LibraryAction, current_user: dict = Depends(get_current_user)):
    conn = get_db()
    cur = conn.cursor()
    try:
        # La restricción global antigua se conserva temporalmente. Bloqueamos
        # la fila para impedir que un usuario modifique la biblioteca de otro.
        cur.execute(
            """
            SELECT id, user_id
            FROM user_library
            WHERE track_id = %s AND list_type = %s
            FOR UPDATE
            """,
            (action.track_id, action.list_type),
        )
        existing = cur.fetchone()
        if existing:
            owner_id = existing["user_id"]
            if owner_id is None:
                raise HTTPException(
                    status_code=409,
                    detail="La fila histórica de biblioteca aún no tiene propietario.",
                )
            if str(owner_id) != current_user["id"]:
                raise HTTPException(status_code=409, detail="El track ya pertenece a otro usuario.")
            cur.execute(
                "UPDATE user_library SET notes = %s WHERE id = %s",
                (action.notes, existing["id"]),
            )
        else:
            cur.execute(
                """
                INSERT INTO user_library (track_id, list_type, notes, user_id)
                VALUES (%s, %s, %s, %s)
                RETURNING id
                """,
                (action.track_id, action.list_type, action.notes, current_user["id"]),
            )
        conn.commit()
        return {"status": "saved"}
    except HTTPException:
        conn.rollback()
        raise
    except Exception as exc:
        conn.rollback()
        raise HTTPException(status_code=400, detail="No se pudo guardar el track.") from exc
    finally:
        cur.close()
        conn.close()


@app.get("/api/library/{list_type}")
def get_library(
    list_type: Literal["collection", "dig_later", "history"],
    current_user: dict = Depends(get_current_user),
):
    conn = get_db()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT t.id, t.youtube_id, t.title, t.channel_name, t.bpm,
                   t.musical_key, t.thumbnail_url, ul.notes, ul.created_at
            FROM user_library ul
            JOIN tracks t ON t.id = ul.track_id
            WHERE ul.list_type = %s AND ul.user_id = %s
            ORDER BY ul.created_at DESC
            """,
            (list_type, current_user["id"]),
        )
        return cur.fetchall()
    finally:
        cur.close()
        conn.close()

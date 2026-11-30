import os
import sys
import yt_dlp
import psycopg2
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv
from audio_analyzer import download_and_analyze_youtube, _build_ydl_opts

load_dotenv()

INDEXER_STATUS = {
    "running": False,
    "processed": 0,
    "total": 0,
    "saved": 0,
    "last_error": None,
}


def get_db_connection():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL no configurada.")
    if "sslmode=" not in db_url:
        sep = "&" if "?" in db_url else "?"
        db_url = f"{db_url}{sep}sslmode=require"
    conn = psycopg2.connect(db_url)
    register_vector(conn)
    return conn


def index_playlist_or_channel(playlist_url: str, max_tracks: int = 30):
    INDEXER_STATUS.update({"running": True, "processed": 0, "total": 0, "saved": 0, "last_error": None})
    try:
        ydl_opts = _build_ydl_opts(extract_flat=True, playlist_end=max_tracks)
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            playlist_info = ydl.extract_info(playlist_url, download=False)
            entries = playlist_info.get("entries") or []
            if not entries and playlist_info.get("id"):
                entries = [playlist_info]

        INDEXER_STATUS["total"] = len(entries)
        if not entries:
            INDEXER_STATUS["last_error"] = "No se encontraron videos en esa URL de YouTube."
            return

        conn = get_db_connection()
        cur = conn.cursor()

        print(f"[SDB INDEXER] Encontrados {len(entries)} elementos. Iniciando procesamiento...", flush=True)

        for idx, entry in enumerate(entries, start=1):
            INDEXER_STATUS["processed"] = idx
            video_id = entry.get("id")
            if not video_id:
                continue

            cur.execute("SELECT 1 FROM tracks WHERE youtube_id = %s", (video_id,))
            if cur.fetchone():
                print(f"[{idx}/{len(entries)}] Saltando (ya indexado): {video_id}", flush=True)
                continue

            video_url = f"https://www.youtube.com/watch?v={video_id}"
            try:
                print(f"[{idx}/{len(entries)}] Analizando: {entry.get('title', video_id)}...", flush=True)
                data = download_and_analyze_youtube(video_url)

                cur.execute(
                    """
                    INSERT INTO tracks (
                        youtube_id, title, channel_name, duration_sec,
                        bpm, musical_key, energy_score, thumbnail_url, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (youtube_id) DO NOTHING
                    """,
                    (
                        data["youtube_id"],
                        data["title"],
                        data["channel_name"],
                        data["duration_sec"],
                        data["bpm"],
                        data["musical_key"],
                        data["energy_score"],
                        data["thumbnail_url"],
                        data["embedding"],
                    ),
                )
                conn.commit()
                INDEXER_STATUS["saved"] += 1
                print(f"   -> Guardado: {data['bpm']} BPM | Key {data['musical_key']}", flush=True)
            except Exception as e:
                conn.rollback()
                INDEXER_STATUS["last_error"] = str(e)[:180]
                print(f"   -> Error con {video_id}: {e}", flush=True)

        cur.close()
        conn.close()
        print("[SDB INDEXER] Lote finalizado.", flush=True)
    except Exception as e:
        INDEXER_STATUS["last_error"] = str(e)[:180]
        print(f"[SDB INDEXER] Error fatal: {e}", flush=True)
    finally:
        INDEXER_STATUS["running"] = False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python indexer.py <URL_PLAYLIST_O_CANAL_YOUTUBE> [cantidad_max]")
        sys.exit(1)

    url = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    index_playlist_or_channel(url, max_tracks=limit)

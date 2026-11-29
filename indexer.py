import os
import sys
import yt_dlp
import psycopg2
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv
from audio_analyzer import download_and_analyze_youtube

load_dotenv()


def get_db_connection():
    conn = psycopg2.connect(os.getenv("DATABASE_URL"))
    register_vector(conn)
    return conn


def index_playlist_or_channel(playlist_url: str, max_tracks: int = 30):
    ydl_opts = {
        "extract_flat": True,
        "playlistend": max_tracks,
        "quiet": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        playlist_info = ydl.extract_info(playlist_url, download=False)
        entries = playlist_info.get("entries", [])

    conn = get_db_connection()
    cur = conn.cursor()

    print(f"[SDB INDEXER] Encontrados {len(entries)} elementos. Iniciando procesamiento...")

    for idx, entry in enumerate(entries, start=1):
        video_id = entry.get("id")
        if not video_id:
            continue

        cur.execute("SELECT 1 FROM tracks WHERE youtube_id = %s", (video_id,))
        if cur.fetchone():
            print(f"[{idx}/{len(entries)}] Saltando (ya indexado): {video_id}")
            continue

        video_url = f"https://www.youtube.com/watch?v={video_id}"
        try:
            print(f"[{idx}/{len(entries)}] Analizando: {entry.get('title', video_id)}...")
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
            print(f"   -> Guardado: {data['bpm']} BPM | Key {data['musical_key']}")
        except Exception as e:
            conn.rollback()
            print(f"   -> Error con {video_id}: {e}")

    cur.close()
    conn.close()
    print("[SDB INDEXER] Lote finalizado.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python indexer.py <URL_PLAYLIST_O_CANAL_YOUTUBE> [cantidad_max]")
        sys.exit(1)

    url = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    index_playlist_or_channel(url, max_tracks=limit)

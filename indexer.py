from urllib.parse import urlparse, parse_qs
import urllib.request
import xml.etree.ElementTree as ET
import base64
import binascii
import os
import sys
import tempfile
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


def _fetch_entries_from_playlist_feed(playlist_id: str, max_tracks: int) -> list[dict]:
    """Lee los videos de una playlist pública vía el feed Atom XML oficial de YouTube (evita bloqueo [youtube:tab])."""
    feed_url = f"https://www.youtube.com/feeds/videos.xml?playlist_id={playlist_id}"
    req = urllib.request.Request(feed_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        xml_data = resp.read()
    root = ET.fromstring(xml_data)
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "yt": "http://www.youtube.com/xml/schemas/2015",
    }
    entries = []
    for entry in root.findall("atom:entry", ns)[:max_tracks]:
        vid_el = entry.find("yt:videoId", ns)
        title_el = entry.find("atom:title", ns)
        if vid_el is not None and vid_el.text:
            entries.append({
                "id": vid_el.text.strip(),
                "title": title_el.text.strip() if (title_el is not None and title_el.text) else vid_el.text.strip(),
            })
    return entries


def _normalize_playlist_url(url: str) -> tuple[str, str | None]:
    """Devuelve (url_limpia, playlist_id_si_existe)."""
    parsed = urlparse(url.strip())
    qs = parse_qs(parsed.query)
    if "list" in qs and qs["list"]:
        list_id = qs["list"][0]
        if not list_id.startswith("RD"):
            return f"https://www.youtube.com/playlist?list={list_id}", list_id
    return url.strip(), None


def _build_playlist_ydl_opts(max_tracks: int) -> tuple[dict, str | None]:
    """Configura yt-dlp para listar hasta 100 entradas usando cookies si existen."""
    max_tracks = max(1, min(int(max_tracks), 100))
    opts = _build_ydl_opts(extract_flat=True, playlist_end=max_tracks)
    opts.update({
        "skip_download": True,
        "ignoreerrors": True,
        "noplaylist": False,
    })

    cookie_path = None
    cookies_b64 = os.getenv("YOUTUBE_COOKIES_B64", "").strip()
    if cookies_b64:
        try:
            cookie_bytes = base64.b64decode(cookies_b64, validate=True)
            if not cookie_bytes:
                raise ValueError("cookie vacía")
            cookie_file = tempfile.NamedTemporaryFile(
                mode="wb", prefix="sdb_yt_", suffix=".txt", delete=False
            )
            cookie_file.write(cookie_bytes)
            cookie_file.close()
            cookie_path = cookie_file.name
            opts["cookiefile"] = cookie_path
            opts["extractor_args"] = {
                "youtube": {
                    "player_client": ["tv_embedded", "mweb", "android_vr", "web"],
                }
            }
        except (ValueError, binascii.Error) as cookie_err:
            print(f"[SDB INDEXER] Cookies inválidas; se continúa sin cookies: {cookie_err}", flush=True)
    else:
        opts["extractor_args"] = {
            "youtube": {
                "player_client": ["android_vr", "tv_embedded", "ios"],
            }
        }

    return opts, cookie_path


def index_playlist_or_channel(playlist_url: str, max_tracks: int = 30):
    max_tracks = max(1, min(int(max_tracks), 100))
    if INDEXER_STATUS["running"]:
        INDEXER_STATUS["last_error"] = "Ya hay una indexación en curso."
        print("[SDB INDEXER] Solicitud ignorada: ya hay una indexación en curso.", flush=True)
        return

    INDEXER_STATUS.update({"running": True, "processed": 0, "total": 0, "saved": 0, "last_error": None})
    try:
        clean_url, playlist_id = _normalize_playlist_url(playlist_url)
        entries = []

        # yt-dlp es el método principal: el feed Atom suele devolver solo una página.
        cookie_path = None
        try:
            ydl_opts, cookie_path = _build_playlist_ydl_opts(max_tracks)
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                playlist_info = ydl.extract_info(clean_url, download=False)
            if playlist_info:
                entries = [e for e in (playlist_info.get("entries") or []) if e]
                if not entries and playlist_info.get("id"):
                    entries = [playlist_info]
        except Exception as ytdlp_err:
            print(f"[SDB INDEXER] yt-dlp no pudo listar la URL ({ytdlp_err}), usando feed Atom...", flush=True)
        finally:
            if cookie_path:
                try:
                    os.unlink(cookie_path)
                except OSError:
                    pass

        # Respaldo para playlists públicas cuando YouTube bloquea la extracción.
        if not entries and playlist_id:
            try:
                entries = _fetch_entries_from_playlist_feed(playlist_id, max_tracks)
            except Exception as feed_err:
                print(f"[SDB INDEXER] Feed Atom no disponible ({feed_err}).", flush=True)

        entries = entries[:max_tracks]
        if not entries:
            INDEXER_STATUS["last_error"] = "YouTube no devolvió datos (verifica que la playlist sea Pública)."
            return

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

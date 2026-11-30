import gc
import os
import tempfile
import numpy as np
import librosa
import torch
import yt_dlp
from transformers import ClapModel, ClapProcessor

MODEL_NAME = "laion/clap-htsat-unfused"
_processor = None
_model = None
_clap_disabled = False


def _has_enough_ram_for_clap() -> bool:
    """Verifica si el contenedor tiene >= 1.8 GB de RAM libre o si se forzó modo ligero."""
    if os.getenv("USE_LIGHT_EMBEDDER", "").lower() in ("1", "true", "yes"):
        return False
    try:
        for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            if os.path.exists(path):
                val = open(path).read().strip()
                if val.isdigit():
                    limit_gb = int(val) / (1024 ** 3)
                    if limit_gb < 1.8:
                        return False
    except Exception:
        pass
    return True


def get_clap_model():
    """Carga el modelo LAION-CLAP solo si hay RAM suficiente; si no, activa el motor espectral ligero."""
    global _processor, _model, _clap_disabled
    if _clap_disabled:
        return None, None
    if not _has_enough_ram_for_clap():
        _clap_disabled = True
        return None, None
    if _processor is None or _model is None:
        try:
            _processor = ClapProcessor.from_pretrained(MODEL_NAME)
            _model = ClapModel.from_pretrained(MODEL_NAME, low_cpu_mem_usage=True)
            _model.eval()
        except Exception:
            _clap_disabled = True
            return None, None
    return _processor, _model


def _extract_spectral_512_embedding(y: np.ndarray, sr: int) -> list[float]:
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_mean = np.mean(mel_db, axis=1)
    mel_std = np.std(mel_db, axis=1)

    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=64)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_delta = np.mean(librosa.feature.delta(mfcc), axis=1)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    contrast_stats = np.concatenate([np.mean(contrast, axis=1), np.std(contrast, axis=1)])

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_stats = np.concatenate([np.mean(chroma, axis=1), np.std(chroma, axis=1)])

    mel_p90 = np.percentile(mel_db, 90, axis=1)[:90]

    vec = np.concatenate([mel_mean, mel_std, mfcc_mean, mfcc_delta, contrast_stats, chroma_stats, mel_p90]).astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


CAMELOT_MAP = {
    ('C', 'major'): '8B',  ('A', 'minor'): '8A',
    ('G', 'major'): '9B',  ('E', 'minor'): '9A',
    ('D', 'major'): '10B', ('B', 'minor'): '10A',
    ('A', 'major'): '11B', ('F#', 'minor'): '11A',
    ('E', 'major'): '12B', ('C#', 'minor'): '12A',
    ('B', 'major'): '1B',  ('G#', 'minor'): '1A',
    ('F#', 'major'): '2B', ('D#', 'minor'): '2A',
    ('C#', 'major'): '3B', ('A#', 'minor'): '3A',
    ('G#', 'major'): '4B', ('F', 'minor'): '4A',
    ('D#', 'major'): '5B', ('C', 'minor'): '5A',
    ('A#', 'major'): '6B', ('G', 'minor'): '6A',
    ('F', 'major'): '7B',  ('D', 'minor'): '7A',
}
NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def estimate_camelot_key(y: np.ndarray, sr: int) -> str:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_vals = np.sum(chroma, axis=1)
    root_idx = int(np.argmax(chroma_vals))
    root_note = NOTES[root_idx]

    minor_third = chroma_vals[(root_idx + 3) % 12]
    major_third = chroma_vals[(root_idx + 4) % 12]
    mode = 'minor' if minor_third > major_third else 'major'
    return CAMELOT_MAP.get((root_note, mode), '8A')


def extract_features_from_array(y: np.ndarray, sr: int) -> dict:
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    if bpm <= 0:
        bpm = 125.0
    elif bpm < 85:
        bpm *= 2
    elif bpm > 165:
        bpm /= 2

    camelot_key = estimate_camelot_key(y, sr)
    rms = float(np.mean(librosa.feature.rms(y=y)))
    energy = min(round(rms * 5.0, 3), 1.0)

    processor, model = get_clap_model()
    if processor is not None and model is not None:
        y_48k = librosa.resample(y, orig_sr=sr, target_sr=48000) if sr != 48000 else y
        inputs = processor(audios=y_48k, sampling_rate=48000, return_tensors="pt")
        with torch.no_grad():
            audio_embed = model.get_audio_features(**inputs)
            audio_embed = audio_embed / audio_embed.norm(p=2, dim=-1, keepdim=True)
        vector = audio_embed.squeeze().cpu().numpy().tolist()
        del y_48k, inputs, audio_embed
    else:
        vector = _extract_spectral_512_embedding(y, sr)

    gc.collect()

    return {
        "bpm": round(bpm, 2),
        "musical_key": camelot_key,
        "energy_score": energy,
        "embedding": vector,
    }


def _build_ydl_opts(
    out_template: str | None = None,
    extract_flat: bool = False,
    playlist_end: int | None = None,
    use_cookies: bool = True
) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "geo_bypass": True,
        "nocheckcertificate": True,
        "ignoreerrors": False,
    }
    if extract_flat:
        opts["extract_flat"] = "in_playlist"
        if playlist_end:
            opts["playlistend"] = playlist_end
    else:
        opts["format"] = "bestaudio*/best"
        opts["noplaylist"] = True
        cookies_b64 = os.getenv("YOUTUBE_COOKIES_B64", "").strip() if use_cookies else ""
        if cookies_b64:
            import base64
            cookie_path = "/tmp/yt_cookies.txt"
            with open(cookie_path, "wb") as cf:
                cf.write(base64.b64decode(cookies_b64))
            opts["cookiefile"] = cookie_path
            opts["extractor_args"] = {
                "youtube": {
                    "player_client": ["tv_embedded", "mweb", "android_vr", "web"],
                }
            }
        else:
            opts["extractor_args"] = {
                "youtube": {
                    "player_client": ["android_vr", "tv_embedded", "ios"],
                }
            }
        if out_template:
            opts["outtmpl"] = out_template
        opts["postprocessors"] = [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "128",
        }]
    return opts


def download_and_analyze_youtube(url: str, sample_offset: int = 45, sample_duration: int = 45) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_template = os.path.join(tmpdir, "%(id)s.%(ext)s")
        info = None

        # 1. Intentar con cookies (si existen) y fallback automático a clientes sin cookies si caducaron
        for attempt_cookies in ([True, False] if os.getenv("YOUTUBE_COOKIES_B64", "").strip() else [False]):
            try:
                ydl_opts = _build_ydl_opts(out_template=out_template, use_cookies=attempt_cookies)
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                if info:
                    break
            except Exception:
                if not attempt_cookies:
                    raise

        if not info:
            raise RuntimeError("No se pudo obtener información del audio en YouTube.")

        if "entries" in info and info["entries"]:
            info = info["entries"][0]

        video_id = info["id"]
        wav_path = os.path.join(tmpdir, f"{video_id}.wav")

        if not os.path.exists(wav_path):
            files = [f for f in os.listdir(tmpdir) if f.endswith(".wav")]
            if not files:
                raise RuntimeError("No se pudo extraer el flujo de audio WAV desde YouTube.")
            wav_path = os.path.join(tmpdir, files[0])

        duration = int(info.get("duration") or 0)
        offset = sample_offset if duration > (sample_offset + sample_duration) else 0

        y, sr = librosa.load(wav_path, sr=22050, offset=offset, duration=sample_duration, mono=True)
        features = extract_features_from_array(y, sr)
        del y
        gc.collect()

        return {
            "youtube_id": video_id,
            "title": info.get("title", "Sin título"),
            "channel_name": info.get("uploader", "Desconocido"),
            "duration_sec": duration,
            "thumbnail_url": info.get("thumbnail") or f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
            **features,
        }

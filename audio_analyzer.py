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


def get_clap_model():
    """Carga el modelo LAION-CLAP bajo demanda para evitar picos de RAM al iniciar el servidor."""
    global _processor, _model
    if _processor is None or _model is None:
        _processor = ClapProcessor.from_pretrained(MODEL_NAME)
        _model = ClapModel.from_pretrained(MODEL_NAME, low_cpu_mem_usage=True)
        _model.eval()
    return _processor, _model


# Mapeo de tonalidad a rueda Camelot para mezclas armónicas DJ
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
    # 1. Cálculo y normalización de BPM para música electrónica
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    if bpm < 85:
        bpm *= 2
    elif bpm > 165:
        bpm /= 2

    # 2. Clave Camelot y Energía RMS
    camelot_key = estimate_camelot_key(y, sr)
    rms = float(np.mean(librosa.feature.rms(y=y)))
    energy = min(round(rms * 5.0, 3), 1.0)

    # 3. Embedding acústico CLAP (requiere 48kHz)
    processor, model = get_clap_model()
    y_48k = librosa.resample(y, orig_sr=sr, target_sr=48000) if sr != 48000 else y
    inputs = processor(audios=y_48k, sampling_rate=48000, return_tensors="pt")
    with torch.no_grad():
        audio_embed = model.get_audio_features(**inputs)
        audio_embed = audio_embed / audio_embed.norm(p=2, dim=-1, keepdim=True)

    vector = audio_embed.squeeze().cpu().numpy().tolist()

    # Liberar tensores y arrays temporales de memoria
    del y_48k, inputs, audio_embed
    gc.collect()

    return {
        "bpm": round(bpm, 2),
        "musical_key": camelot_key,
        "energy_score": energy,
        "embedding": vector,
    }


def download_and_analyze_youtube(url: str, sample_offset: int = 45, sample_duration: int = 45) -> dict:
    """
    Descarga audio temporalmente (soporta URLs directas o consultas 'ytsearch1:...'),
    extrae la huella matemática del sonido y borra el archivo al instante.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        out_template = os.path.join(tmpdir, "%(id)s.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_template,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "128",
            }],
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if "entries" in info and info["entries"]:
                info = info["entries"][0]

            video_id = info["id"]
            wav_path = os.path.join(tmpdir, f"{video_id}.wav")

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

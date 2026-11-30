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
    ('E', 'major'): '12B

"""Audio pipeline — Phase 1/2 ka hissa.

Har audio ko ek hi format mein badalta hai (16kHz mono wav), taaki
aage ke saare layers ko hamesha ek jaisa input mile.
"""

import hashlib

import librosa
import soundfile as sf

TARGET_SR = 16000  # sample rate — saare layers isi par chalenge


def sha256_of_file(path: str) -> str:
    """File ka SHA-256 hash — digital ungli ka nishan jaisa.
    File mein ek akshar bhi badla to hash badal jayega."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_audio(input_path: str, output_path: str) -> dict:
    """Kisi bhi audio file (mp3/wav/m4a) ko 16kHz mono wav mein badlo.

    Returns: duration aur sample rate ki basic jaankari.
    """
    y, sr = librosa.load(input_path, sr=TARGET_SR, mono=True)
    sf.write(output_path, y, TARGET_SR)
    duration = len(y) / TARGET_SR
    return {
        "duration_seconds": round(duration, 2),
        "sample_rate": TARGET_SR,
    }

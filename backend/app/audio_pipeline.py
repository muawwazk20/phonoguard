"""PhonoGuard — Implementation Phase 2: Audio Pipeline.

Phase 1 ke baad ka agla step. Phase 1 ki files ko chhede bina, is file ko
`backend/app/` mein daal do — ye usi 16kHz mono wav par kaam karti hai jo
Phase 1 ka `prepare_audio()` banata hai.

Kya karta hai (sirf ye 3 kaam, isse zyada kuch nahi):
  1. Shor kam karna (noise reduction) — spectral subtraction, sabse halki
     (quietest) frames se noise profile nikaal kar.
  2. Mel spectrogram banana — librosa se, 128 mel bands, dB mein.
     Ye spectrogram Phase 3 (physics layers) aur Phase 4 (ML layers) ka
     input hoga.
  3. Basic audio stats nikaalna — duration, RMS, peak, zero-crossing rate,
     spectral centroid. Ye sirf jaankari hai, koi faisla nahi.

Kya NAHI karta hai:
  - Koi detection / risk score / Green-Yellow-Red nahi — woh Phase 5 hai.
  - 11 layers nahi chalata — woh Phase 3/4 hai.
  - Database ka schema nahi badalta — spectrogram `.npy` file ke roop mein
    `uploads/` mein save hota hai, summary API response mein milta hai.

Nayi dependency: koi nahi. `librosa`, `soundfile`, `numpy` — teeno Phase 1
ke `requirements.txt` mein pehle se hain.
"""

import numpy as np
import librosa
import soundfile as sf

TARGET_SR = 16000        # Phase 1 jaisa hi — saare layers isi par chalenge
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128


def reduce_noise(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Shor kam karo (spectral subtraction).

    Tareeka: STFT karo, sabse halki 10% frames se noise ka spectrum
    nikaalo (bolne ke beech ki khamoshi / background shor), use har
    frame se ghatao, phir wapas audio banao. Awaaz ka main hissa
    (jaise 440 Hz ki tone ya boli) bana rehta hai, background shor
    kam ho jata hai.
    """
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag = np.abs(stft)
    phase = np.exp(1j * np.angle(stft))

    # Har frame ki taakat — sabse halki frames = shor ka sample
    frame_energy = np.sqrt(np.mean(mag ** 2, axis=0))
    quiet_cutoff = np.percentile(frame_energy, 10)
    quiet_frames = frame_energy <= quiet_cutoff
    if quiet_frames.sum() < 3:  # bahut chhota clip ho to sabse halki 5 frames lo
        quiet_idx = np.argsort(frame_energy)[:5]
        noise_mag = np.mean(mag[:, quiet_idx], axis=1, keepdims=True)
    else:
        noise_mag = np.mean(mag[:, quiet_frames], axis=1, keepdims=True)

    # Shor ghatao; floor rakho taaki awaaz poori tarah zero na ho
    clean_mag = mag - 1.2 * noise_mag
    clean_mag = np.maximum(clean_mag, 0.02 * mag)

    y_clean = librosa.istft(clean_mag * phase, hop_length=HOP_LENGTH,
                            length=len(y))
    return y_clean.astype(np.float32)


def mel_spectrogram_db(y: np.ndarray, sr: int = TARGET_SR,
                       n_mels: int = N_MELS) -> np.ndarray:
    """Mel spectrogram (dB) — Phase 3/4 ke layers ka input."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                         hop_length=HOP_LENGTH, n_mels=n_mels)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def basic_stats(y: np.ndarray, sr: int = TARGET_SR) -> dict:
    """Sirf jaankari wale stats — koi risk score nahi."""
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr,
                                                 hop_length=HOP_LENGTH)
    return {
        "duration_seconds": round(float(len(y) / sr), 2),
        "sample_rate": int(sr),
        "rms": round(float(np.sqrt(np.mean(y ** 2))), 4),
        "peak": round(float(np.max(np.abs(y))), 4),
        "zero_crossing_rate_mean": round(float(np.mean(zcr)), 4),
        "spectral_centroid_mean_hz": round(float(np.mean(centroid)), 1),
    }


def run_pipeline(clean_wav_path: str, out_dir: str = "uploads") -> dict:
    """Ek Phase 1 wali 16kHz wav file par poori pipeline chalao.

    Returns: summary dict (JSON mein bhejne layak) — stats + spectrogram
    ki shape + save ki gayi files ke naam. Denoised wav aur spectrogram
    `.npy` `out_dir` mein save hote hain.
    """
    import os

    y, sr = librosa.load(clean_wav_path, sr=TARGET_SR, mono=True)
    y_clean = reduce_noise(y, sr)
    spec_db = mel_spectrogram_db(y_clean, sr)
    stats = basic_stats(y_clean, sr)

    base = os.path.splitext(os.path.basename(clean_wav_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    denoised_path = os.path.join(out_dir, f"{base}_denoised.wav")
    spec_path = os.path.join(out_dir, f"{base}_melspec.npy")
    sf.write(denoised_path, y_clean, sr)
    np.save(spec_path, spec_db)

    return {
        **stats,
        "spectrogram_shape": [int(spec_db.shape[0]), int(spec_db.shape[1])],
        "spectrogram_db_min": round(float(spec_db.min()), 1),
        "spectrogram_db_max": round(float(spec_db.max()), 1),
        "denoised_wav": denoised_path,
        "spectrogram_npy": spec_path,
    }

"""PhonoGuard — Implementation Phase 4: ML Layers (3 layers).

Phase 3 ke baad ka agla step. Phase 1/2/3 ki files ko chhede bina, is file
ko `backend/app/` mein daal do — ye usi 16kHz mono wav par kaam karti hai
jo Phase 1 ka `prepare_audio()` banata hai.

Ye 11-layer engine ke aakhri 3 layers hain — ML layers. Physics layers
(Phase 3) awaaz ki physical khaasiyat naapte the; ye 3 layers awaaz ke
STATISTICAL pattern dekhte hain — poore clip ko ek feature vector ki
tarah, na ke frame-by-frame physics:
  1. Entropy — spectrum ki entropy: kitni bikhri hui ya kitni jammi hui
     hai taakat; synthetic/over-regular audio ki entropy unnaturally
     kam ya unnaturally uniform hoti hai.
  2. Dynamics — waqt ke saath taakat (energy) ka utaar-chadhaav;
     bilkul flat/robotic dynamics machine jaisi hoti hai.
  3. Manifold Distance — clip ka feature vector "insani jaisi" awaaz
     ke reference centre se kitna door hai (Mahalanobis-style distance).

Score ka matlab (har layer mein ek jaisa, Phase 3 jaisa hi):
  - score 0-100 hai. 100 = bilkul insani awaaz jaisa, 0 = bahut shaq wala.
  - passed = score 50 ya usse upar.
  - detail = ek line mein batata hai layer ne kya dekha.

BAHUT ZAROORI — thresholds aur reference values ke baare mein:
  Neeche likhe saare pass/fail numbers aur Manifold Distance ke
  reference centre/scale INITIAL / PROPOSED hain — ye kitaabon aur aam
  taur par jaani jaane waali ranges se liye gaye hain, inhe ASVspoof
  2019 dataset par test karke calibrate karna BAAKI hai. Reference
  centre kisi asli dataset par train NAHI hua — ye placeholder values
  hain (code mein PROPOSED likha hai). Inhe "proven", "trained" ya
  "final" mat samjho. Sirf ek layer ka fail hona "ye fake hai" nahi
  kehta — aakhri faisla Phase 5 ka risk engine karega, saare layers ko
  mila kar. Chhote clip (2 second se kam) mein kuch layers neutral
  score (50) de sakte hain — woh "pata nahi" hai, "fake" nahi.

Kya NAHI karta hai:
  - Koi risk score / Green-Yellow-Red nahi — woh Phase 5 hai.
  - Koi model train nahi karta — ye pehla kaam karne wala version hai,
    trained ML model nahi. Asli training (ASVspoof 2019 par) Phase 4 ke
    agle step mein aayegi; tab reference values real statistics se
    badli jayengi.
  - Koi file save nahi karta, database nahi badalta.

Nayi dependency: `scikit-learn` — Phase 1 ke `requirements.txt` mein
pehle se hai (librosa ke saath aata hai). `numpy` + `librosa` +
`soundfile` bhi pehle se hain. PyTorch istemal NAHI hua — bhaari hai
aur framework ka faisla abhi baaki hai.
"""

import numpy as np
import librosa
from sklearn.metrics import pairwise_distances

TARGET_SR = 16000        # Phase 1/2/3 jaisa hi — saare layers isi par chalenge
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 13

# ---------------------------------------------------------------------------
# Chhote helpers (Phase 3 jaise hi)
# ---------------------------------------------------------------------------


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    """Number ko 0-100 ke andar rakho."""
    return float(min(hi, max(lo, x)))


def _band_score(value: float, good_lo: float, good_hi: float,
                bad_lo: float, bad_hi: float) -> float:
    """Ek naap ko 0-100 score mein badlo.

    - value `good_lo` aur `good_hi` ke beech ho to score 100.
    - `bad_lo` se neeche ya `bad_hi` se upar ho to score 0.
    - Beech mein seedha (linear) ghatao — koi chhupa hua formula nahi.
    """
    if good_lo <= value <= good_hi:
        return 100.0
    if value <= bad_lo or value >= bad_hi:
        return 0.0
    if value < good_lo:  # neeche wali dhalan
        return 100.0 * (value - bad_lo) / (good_lo - bad_lo)
    return 100.0 * (bad_hi - value) / (bad_hi - good_hi)  # upar wali dhalan


def _layer_result(score: float, threshold: float, detail: str) -> dict:
    """Har layer ka ek jaisa jawab: score, passed, detail."""
    score = round(_clamp(score), 1)
    return {
        "score": score,
        "passed": bool(score >= threshold),
        "detail": detail,
    }


def _neutral(detail: str) -> dict:
    """Jab layer kuch keh hi na sake (khamoshi, clip bahut chhota) — to
    50 (neutral = "pata nahi"), kabhi crash mat karo."""
    return {"score": 50.0, "passed": False, "detail": detail}


# ---------------------------------------------------------------------------
# Shared features — ek baar nikaalo, saare layers use karenge
# ---------------------------------------------------------------------------


def _compute_features(y: np.ndarray, sr: int = TARGET_SR) -> dict:
    """Ek baar mein saare shared features nikaalo.

    - mel spectrogram (power + dB) — entropy layer ke liye
    - RMS energy contour — dynamics layer ke liye
    - MFCC (13) + spectral centroid/bandwidth/rolloff, ZCR, flatness —
      manifold layer ke feature vector ke liye
    """
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                         hop_length=HOP_LENGTH, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Per-frame spectral entropy: har frame mein mel power ko probability
    # distribution mano, phir Shannon entropy (log(n_mels) se normalize).
    p = mel / (np.sum(mel, axis=0, keepdims=True) + 1e-12)
    entropy = -np.sum(p * np.log(p + 1e-12), axis=0) / np.log(N_MELS)

    rms = librosa.feature.rms(y=y, frame_length=N_FFT,
                              hop_length=HOP_LENGTH)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]

    return {
        "y": y, "sr": sr,
        "mel_db": mel_db,
        "entropy": entropy,
        "rms": rms,
        "mfcc": mfcc,
        "centroid": centroid,
        "bandwidth": bandwidth,
        "rolloff": rolloff,
        "zcr": zcr,
        "flatness": flatness,
        "duration_seconds": float(len(y) / sr),
    }


# ---------------------------------------------------------------------------
# Layer 1 — Entropy
# ---------------------------------------------------------------------------


def layer_entropy(feat: dict) -> dict:
    """Spectrum ki entropy — taakat kitni bikhri hui hai.

    Ek line mein: asli boli mein spectrum na to ek jagah jama hota hai
    (shuddh tone — entropy bahut kam) aur na hi har jagah barabar
    (safed shor — entropy ~1); beech mein rehta hai, aur frame to
    frame badalta rehta hai (phonemes badalte hain). Synthetic ya
    over-regular audio ki entropy unnaturally kam ya unnaturally
    uniform (frame-to-frame std ~0) hoti hai.
    """
    entropy = feat["entropy"]
    if len(entropy) < 5:
        return _neutral("frames bahut kam — entropy nahi naapi")
    ent_mean = float(np.mean(entropy))
    ent_std = float(np.std(entropy))
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    # 60% wazan mean par (bikhraav kitna), 40% std par (badlaav kitna).
    score_mean = _band_score(ent_mean, good_lo=0.55, good_hi=0.85,
                             bad_lo=0.25, bad_hi=0.97)
    score_std = _band_score(ent_std, good_lo=0.03, good_hi=0.15,
                            bad_lo=0.005, bad_hi=0.30)
    score = 0.6 * score_mean + 0.4 * score_std
    return _layer_result(
        score, 50,
        f"entropy mean {ent_mean:.2f}, std {ent_std:.3f} "
        f"(spectral entropy, 0-1)")


# ---------------------------------------------------------------------------
# Layer 2 — Dynamics
# ---------------------------------------------------------------------------


def layer_dynamics(feat: dict) -> dict:
    """Waqt ke saath taakat (energy) ka utaar-chadhaav.

    Ek line mein: bolte waqt awaaz kabhi tez, kabhi halki hoti hai —
    syllables aur rukawat se energy contour upar-neeche hota rehta
    hai. Bilkul flat energy (hamesha ek jaisi taakat) robotic/
    machine jaisi hoti hai; bahut zyada be-tarteeb utaar-chadhaav
    bhi natural nahi hota.
    """
    rms = feat["rms"]
    if len(rms) < 5:
        return _neutral("frames bahut kam — dynamics nahi naapi")
    mean_rms = float(np.mean(rms)) + 1e-12
    cv = float(np.std(rms) / mean_rms)  # coefficient of variation
    lo = float(np.percentile(rms, 5)) + 1e-12
    hi = float(np.percentile(rms, 95)) + 1e-12
    dyn_range_db = float(20 * np.log10(hi / lo))
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    score_cv = _band_score(cv, good_lo=0.4, good_hi=1.2,
                           bad_lo=0.05, bad_hi=2.0)
    score_range = _band_score(dyn_range_db, good_lo=12.0, good_hi=30.0,
                              bad_lo=2.0, bad_hi=45.0)
    score = 0.5 * score_cv + 0.5 * score_range
    return _layer_result(
        score, 50,
        f"energy CV {cv:.2f}, dynamic range {dyn_range_db:.1f} dB")


# ---------------------------------------------------------------------------
# Layer 3 — Manifold Distance
# ---------------------------------------------------------------------------

# PROPOSED reference centre — ye values kisi dataset par train NAHI hui.
# Ye aam taur par jaani jaane waali speech ranges se andaze par rakhi
# gayi placeholder values hain. ASVspoof 2019 par real statistics
# nikaal kar inhe badalna hai — tab tak inhe "trained" mat samjho.
# Har feature ke liye (centre, scale): scale = us feature ki typical
# spread, taaki Mahalanobis distance mein har feature ka barabar wazan ho.
_MANIFOLD_CENTRE = np.array([
    1500.0,   # spectral centroid mean (Hz) — boli ~1000-2500 Hz
    1800.0,   # spectral bandwidth mean (Hz) — boli ~1200-2500 Hz
    3500.0,   # spectral rolloff mean (Hz) — boli ~3000-4500 Hz
    0.08,     # zero-crossing rate mean — boli ~0.05-0.15
    0.05,     # spectral flatness mean — voiced boli ~0.01-0.10
    0.0,      # MFCC-2 mean (librosa index 1) — placeholder
    0.0,      # MFCC-3 mean (librosa index 2) — placeholder
])
_MANIFOLD_SCALE = np.array([
    800.0,    # centroid spread
    700.0,    # bandwidth spread
    1200.0,   # rolloff spread
    0.05,     # zcr spread
    0.05,     # flatness spread
    30.0,     # MFCC spread
    30.0,     # MFCC spread
])
# Inverse covariance (diagonal) — Mahalanobis distance ke liye.
_MANIFOLD_VI = np.diag(1.0 / (_MANIFOLD_SCALE ** 2))


def _manifold_vector(feat: dict) -> np.ndarray:
    """Clip ko ek feature vector mein badlo — centre ke order mein."""
    mfcc_mean = np.mean(feat["mfcc"], axis=1)
    return np.array([
        float(np.mean(feat["centroid"])),
        float(np.mean(feat["bandwidth"])),
        float(np.mean(feat["rolloff"])),
        float(np.mean(feat["zcr"])),
        float(np.mean(feat["flatness"])),
        float(mfcc_mean[1]),
        float(mfcc_mean[2]),
    ])


def layer_manifold_distance(feat: dict) -> dict:
    """Clip "insani jaisi" awaaz se kitna door hai.

    Ek line mein: clip ke 7 features (centroid, bandwidth, rolloff,
    ZCR, flatness, MFCC-2, MFCC-3) ko ek vector mano aur dekho woh
    reference centre se Mahalanobis distance mein kitna door hai —
    paas ho to insani jaisa, door ho to shaq wala. Ye "manifold" ka
    bahut seedha version hai: asli manifold learning (PCA/UMAP jaisi)
    ke liye real data chahiye, jo abhi nahi hai.

    IMAANDAAR NOTE: reference centre PROPOSED placeholder hai — kisi
    dataset par train nahi hua. Isliye is layer ka score abhi sirf
    "ye clip mere andaze wale centre se kitna door hai" kehta hai,
    "ye fake hai" nahi. ASVspoof 2019 par real centroid banne ke baad
    hi iska matlab pakka hoga.
    """
    if feat["mel_db"].shape[1] < 5:
        return _neutral("frames bahut kam — manifold distance nahi naapi")
    vec = _manifold_vector(feat)
    # sklearn se Mahalanobis distance (diagonal covariance ke saath).
    dist = float(pairwise_distances(
        vec.reshape(1, -1),
        _MANIFOLD_CENTRE.reshape(1, -1),
        metric="mahalanobis", VI=_MANIFOLD_VI)[0, 0])
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    # Distance 1.5 tak poora score, 4.0 par zero.
    score = _band_score(dist, good_lo=0.0, good_hi=1.5,
                        bad_lo=-1.0, bad_hi=4.0)
    return _layer_result(
        score, 50,
        f"manifold distance {dist:.2f} (PROPOSED centre se)")


# ---------------------------------------------------------------------------
# Sab layers ek saath
# ---------------------------------------------------------------------------

LAYER_NAMES = [
    "Entropy",
    "Dynamics",
    "Manifold Distance",
]

_LAYER_FUNCS = [
    layer_entropy,
    layer_dynamics,
    layer_manifold_distance,
]


def run_ml_layers(clean_wav_path: str) -> dict:
    """Ek Phase 1 wali 16kHz wav file par 3 ML layers chalao.

    Returns: summary dict (JSON mein bhejne layak) — har layer ka
    score/passed/detail, layers ki list, aur kul mila kar mean score
    + kitne layers pass hue. Koi file save nahi karta.
    """
    y, sr = librosa.load(clean_wav_path, sr=TARGET_SR, mono=True)
    too_short = len(y) < int(0.1 * sr)
    silent = float(np.sqrt(np.mean(y ** 2))) < 1e-6

    if too_short:
        # 0.1 second se chhota clip — kuch naapna bekaar hai
        layers = [
            {"layer_name": name, **_neutral("clip bahut chhota (<0.1s)")}
            for name in LAYER_NAMES
        ]
    elif silent:
        # Poori khamoshi — spectrum/energy kuch nahi milega
        layers = [
            {"layer_name": name, **_neutral("audio mein khamoshi hai")}
            for name in LAYER_NAMES
        ]
    else:
        feat = _compute_features(y, sr)
        layers = []
        for name, func in zip(LAYER_NAMES, _LAYER_FUNCS):
            try:
                result = func(feat)
            except Exception as exc:  # ek layer girre to baaki chalte rahen
                result = _neutral(f"layer error: {exc}")
            layers.append({"layer_name": name, **result})

    scores = [layer["score"] for layer in layers]
    return {
        "duration_seconds": round(float(len(y) / sr), 2),
        "sample_rate": int(sr),
        "layers": layers,
        "mean_score": round(float(np.mean(scores)), 1),
        "passed_count": int(sum(1 for layer in layers if layer["passed"])),
        "total_layers": len(layers),
    }

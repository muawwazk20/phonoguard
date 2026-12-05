"""PhonoGuard — Implementation Phase 3: Physics Layers (8 layers).

Phase 2 ke baad ka agla step. Phase 1/2 ki files ko chhede bina, is file ko
`backend/app/` mein daal do — ye usi 16kHz mono wav par kaam karti hai jo
Phase 1 ka `prepare_audio()` banata hai.

Ye 11-layer engine ke pehle 8 layers hain — PHYSICS layers. Har layer asli
insani awaaz ki ek physical khaasiyat check karta hai. Har layer ka ek
seedha matlab hai (neeche har function ke docstring mein ek line mein):
  1. Pitch Jitter — sur (pitch) ka halka natural kaanpna
  2. Formant Drift — munh ki harkat se formants ka dheere badalna
  3. Spectral Symmetry — spectrum ka upar-neeche ka asantulan
  4. Phase Coupling — harmonics ka phase-locked hona
  5. Noise Distribution — background shor ka frequency-wise phelna
  6. H1-H2 Ratio — pehle aur doosre harmonic ki taakat ka farq
  7. Breathing/Glottal — saans lene ki khamoshi (pause) ka pattern
  8. Spectro Turbulence — spectrogram ka frame-to-frame badalna

Score ka matlab (har layer mein ek jaisa):
  - score 0-100 hai. 100 = bilkul insani awaaz jaisa, 0 = bahut shaq wala.
  - passed = score 50 ya usse upar (har layer ka apna threshold ho sakta
    hai, function mein likha hai).
  - detail = ek line mein batata hai layer ne kya dekha.

BAHUT ZAROORI — thresholds ke baare mein:
  Neeche likhe saare pass/fail numbers INITIAL / PROPOSED hain — ye kitaabon
  aur aam taur par jaani jaane waali ranges se liye gaye hain, inhe ASVspoof
  2019 dataset par test karke calibrate karna BAAKI hai. Inhe "proven"
  ya "final" mat samjho. Sirf ek layer ka fail hona "ye fake hai" nahi
  kehta — aakhri faisla Phase 5 ka risk engine karega, saare layers ko
  mila kar. Chhote clip (2 second se kam) mein kuch layers neutral
  score (50) de sakte hain — woh "pata nahi" hai, "fake" nahi.

Kya NAHI karta hai:
  - Koi risk score / Green-Yellow-Red nahi — woh Phase 5 hai.
  - ML wale 3 layers nahi — woh Phase 4 hai.
  - Koi file save nahi karta, database nahi badalta.

Nayi dependency: koi nahi. `librosa` + `numpy` — dono Phase 1 ke
`requirements.txt` mein pehle se hain.
"""

import numpy as np
import librosa

TARGET_SR = 16000        # Phase 1/2 jaisa hi — saare layers isi par chalenge
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

# ---------------------------------------------------------------------------
# Chhote helpers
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
    """Jab layer kuch keh hi na sake (khamoshi, f0 nahi mila, clip bahut
    chhota) — to 50 (neutral = "pata nahi"), kabhi crash mat karo."""
    return {"score": 50.0, "passed": False, "detail": detail}


# ---------------------------------------------------------------------------
# Shared features — ek baar nikaalo, saare layers use karenge
# ---------------------------------------------------------------------------


def _compute_features(y: np.ndarray, sr: int = TARGET_SR) -> dict:
    """Ek baar mein saare shared features nikaalo.

    - f0 track (librosa.yin) — sur ki line, frame by frame
    - voiced mask — kaun se frames mein awaaz (voiced) hai
    - STFT magnitude + phase — spectrum aur phase ke layers ke liye
    - mel spectrogram (dB) — turbulence layer ke liye
    """
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag = np.abs(stft)
    phase = np.angle(stft)

    # f0 — yin ko wahi hop do taaki STFT frames se mil jaaye
    f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr,
                     frame_length=N_FFT, hop_length=HOP_LENGTH)
    f0 = np.nan_to_num(f0, nan=0.0)

    # Frame ki taakat — khamoshi wale frames ko voiced mat mano
    frame_rms = np.sqrt(np.mean(mag ** 2, axis=0))
    rms_floor = 0.10 * (np.median(frame_rms) + 1e-12)
    voiced = (f0 > 0) & (frame_rms > rms_floor)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                         hop_length=HOP_LENGTH, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    return {
        "y": y, "sr": sr,
        "stft_mag": mag, "stft_phase": phase,
        "f0": f0, "voiced": voiced, "frame_rms": frame_rms,
        "mel_db": mel_db,
        "duration_seconds": float(len(y) / sr),
        "voiced_fraction": float(np.mean(voiced)) if len(voiced) else 0.0,
    }


# ---------------------------------------------------------------------------
# Layer 1 — Pitch Jitter
# ---------------------------------------------------------------------------


def layer_pitch_jitter(feat: dict) -> dict:
    """Sur ka halka natural kaanpna.

    Ek line mein: asli gala har cycle mein sur ko thoda hilata hai
    (jitter ~0.3%-3%); bilkul perfect sur (jitter ~0) machine jaisa
    lagta hai, aur bahut zyada hilna bhi shaq wala hai.
    """
    f0 = feat["f0"]
    voiced = feat["voiced"]
    idx = np.where(voiced)[0]
    if len(idx) < 5:
        return _neutral("voiced frames bahut kam — f0 nahi mila")

    # Sirf lagataar frames ke jode lo (beech mein gap ho to chhodo)
    diffs, f0s = [], []
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a == 1 and f0[a] > 0 and f0[b] > 0:
            diffs.append(abs(f0[b] - f0[a]))
            f0s.append(f0[a])
    if len(diffs) < 4:
        return _neutral("lagataar voiced frames nahi mile")

    jitter_rel = float(np.mean(diffs) / np.mean(f0s))
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    score = _band_score(jitter_rel, good_lo=0.003, good_hi=0.03,
                        bad_lo=0.0005, bad_hi=0.08)
    return _layer_result(
        score, 50,
        f"jitter {jitter_rel * 100:.2f}% (frame-to-frame f0 badlaav)")


# ---------------------------------------------------------------------------
# Layer 2 — Formant Drift
# ---------------------------------------------------------------------------


def _lpc_formants(frame: np.ndarray, sr: int, order: int = 12):
    """Ek frame se pehle 2 formants (F1, F2) nikaalo — LPC roots se.

    Tareeka: autocorrelation -> Levinson-Durbin se LPC coefficients ->
    roots ke angle se formant frequency. Ye simplified formant tracking
    hai (dynamic programming / smoothing nahi) — isiliye drift ka faisla
    sirf bade farq par hota hai, chhoti gadbad par nahi.
    """
    frame = frame - np.mean(frame)
    if np.sqrt(np.mean(frame ** 2)) < 1e-6:
        return None
    # Autocorrelation
    corr = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    corr = corr[:order + 1]
    if corr[0] <= 0:
        return None
    # Levinson-Durbin
    a = np.zeros(order + 1)
    a[0] = 1.0
    e = corr[0]
    for i in range(1, order + 1):
        acc = corr[i] + np.dot(a[1:i], corr[i - 1:0:-1])
        k = -acc / e
        a[1:i] = a[1:i] + k * a[i - 1:0:-1]
        a[i] = k
        e *= (1 - k * k)
        if e <= 0:
            return None
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0.01]  # upar wala half-plane
    freqs = np.sort(np.arctan2(np.imag(roots), np.real(roots)) * sr
                    / (2 * np.pi))
    formants = [f for f in freqs if 150 < f < 5000]
    if len(formants) < 2:
        return None
    return float(formants[0]), float(formants[1])


def layer_formant_drift(feat: dict) -> dict:
    """Munh ki harkat se formants ka dheere badalna.

    Ek line mein: bolte waqt munh khulta-band hota hai, isliye formants
    (F1, F2) dheere badalte rehte hain; bilkul jamे hue formants ya
    achanak bade jump machine jaisi awaaz ki nishaani hain.
    """
    y, sr = feat["y"], feat["sr"]
    voiced = feat["voiced"]
    idx = np.where(voiced)[0]
    if len(idx) < 8:
        return _neutral("voiced frames bahut kam — formants nahi nape")

    # Zyada se zyada 16 voiced frames, poore clip mein phele hue
    pick = idx[np.linspace(0, len(idx) - 1, min(16, len(idx))).astype(int)]
    f1_list = []
    for i in pick:
        start = int(i * HOP_LENGTH)
        frame = y[start:start + N_FFT]
        if len(frame) < N_FFT:
            continue
        frame = frame * np.hanning(len(frame))
        found = _lpc_formants(frame, sr)
        if found is not None:
            f1_list.append(found[0])
    if len(f1_list) < 5:
        return _neutral("formants nahi nikaale ja sake (shor ya awaaz nahi)")

    f1 = np.array(f1_list)
    drift = float(np.mean(np.abs(np.diff(f1))) / np.mean(f1))
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    score = _band_score(drift, good_lo=0.02, good_hi=0.25,
                        bad_lo=0.005, bad_hi=0.6)
    return _layer_result(
        score, 50,
        f"F1 drift {drift * 100:.1f}% (frame-to-frame F1 badlaav)")


# ---------------------------------------------------------------------------
# Layer 3 — Spectral Symmetry
# ---------------------------------------------------------------------------


def layer_spectral_symmetry(feat: dict) -> dict:
    """Spectrum ka upar-neeche ka asantulan.

    Ek line mein: asli awaaz mein zyada taakat neeche (low frequency)
    hoti hai aur upar dheere kam hoti hai — spectrum ek taraf jhuka
    hota hai; bilkul symmetric (upar-neeche barabar) spectrum
    machine-processed awaaz mein zyada milta hai.
    """
    mag = feat["stft_mag"]
    voiced = feat["voiced"]
    sr = feat["sr"]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    band = (freqs >= 100) & (freqs <= 8000)
    mag_b = mag[band]
    freqs_b = freqs[band]
    if voiced.sum() < 3:
        return _neutral("voiced frames bahut kam — spectrum nahi naapa")

    ratios = []
    for t in np.where(voiced)[0]:
        spec = mag_b[:, t] + 1e-12
        energy = spec ** 2
        centroid = float(np.sum(freqs_b * energy) / np.sum(energy))
        below = float(np.sum(energy[freqs_b < centroid]))
        above = float(np.sum(energy[freqs_b > centroid]))
        ratios.append(below / (above + 1e-12))
    ratio = float(np.median(ratios))
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    score = _band_score(ratio, good_lo=2.0, good_hi=10.0,
                        bad_lo=1.2, bad_hi=30.0)
    return _layer_result(
        score, 50,
        f"neeche/upar energy ratio {ratio:.2f} (centroid ke aas-paas)")


# ---------------------------------------------------------------------------
# Layer 4 — Phase Coupling
# ---------------------------------------------------------------------------


def layer_phase_coupling(feat: dict) -> dict:
    """Harmonics ka phase-locked hona.

    Ek line mein: asli gala ek hi jhatke (glottal pulse) se saare
    harmonics banata hai, isliye unke phase ek saath chalte hain;
    vocoder/synthetic awaaz mein phase aksar be-tarteeb hota hai.
    Ye simplified phase-coherence check hai — poora bicoherence
    analysis nahi (woh bhaari hota hai), sirf harmonics ke phase
    advance ki consistency naapi hai.
    """
    mag = feat["stft_mag"]
    phase = feat["stft_phase"]
    f0 = feat["f0"]
    voiced = feat["voiced"]
    sr = feat["sr"]
    idx = np.where(voiced)[0]
    if len(idx) < 6:
        return _neutral("voiced frames bahut kam — phase nahi naapa")

    deviations = []
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a != 1 or f0[a] <= 0 or f0[b] <= 0:
            continue
        f0_mean = 0.5 * (f0[a] + f0[b])
        for k in range(1, 5):  # pehle 4 harmonics
            bin_idx = int(round(k * f0_mean * N_FFT / sr))
            if bin_idx >= mag.shape[0] or mag[bin_idx, a] < 1e-6:
                continue
            actual = phase[bin_idx, b] - phase[bin_idx, a]
            expected = 2 * np.pi * k * f0_mean * HOP_LENGTH / sr
            dev = (actual - expected + np.pi) % (2 * np.pi) - np.pi
            deviations.append(dev)
    if len(deviations) < 8:
        return _neutral("harmonics ke phase nahi mile")

    # Mean resultant length — 1 = sab deviations ek jaise (coupled),
    # 0 = be-tarteeb (random phase).
    r = float(np.abs(np.mean(np.exp(1j * np.array(deviations)))))
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    score = _band_score(r, good_lo=0.75, good_hi=1.0,
                        bad_lo=0.3, bad_hi=1.01)
    return _layer_result(
        score, 50,
        f"phase coherence {r:.2f} (1 = poori tarah coupled)")


# ---------------------------------------------------------------------------
# Layer 5 — Noise Distribution
# ---------------------------------------------------------------------------


def layer_noise_distribution(feat: dict) -> dict:
    """Background shor ka frequency-wise phelna.

    Ek line mein: asli recording mein shor har frequency par barabar
    nahi hota — neeche zyada, upar kam, aur beech mein utaar-chadhaav
    hota hai; bilkul flat (har jagah barabar) ya ek hi band mein
    atka hua shor machine wala lagta hai.
    """
    mag = feat["stft_mag"]
    sr = feat["sr"]
    frame_rms = feat["frame_rms"]
    n_frames = mag.shape[1]
    n_quiet = max(3, n_frames // 10)
    quiet_idx = np.argsort(frame_rms)[:n_quiet]
    noise_mag = np.mean(mag[:, quiet_idx], axis=1) + 1e-12

    # 100 Hz se 8000 Hz tak 8 log-spaced bands
    edges = np.logspace(np.log10(100), np.log10(8000), 9)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    band_energies = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (freqs >= lo) & (freqs < hi)
        band_energies.append(float(np.mean(noise_mag[m])))
    spread = float(np.std(np.log10(np.array(band_energies) + 1e-12)))
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    score = _band_score(spread, good_lo=0.15, good_hi=0.7,
                        bad_lo=0.05, bad_hi=1.5)
    return _layer_result(
        score, 50,
        f"noise band spread {spread:.2f} (log10 band energies ka std)")


# ---------------------------------------------------------------------------
# Layer 6 — H1-H2 Ratio
# ---------------------------------------------------------------------------


def layer_h1_h2_ratio(feat: dict) -> dict:
    """Pehle aur doosre harmonic ki taakat ka farq.

    Ek line mein: H1 (f0 par) aur H2 (2x f0 par) ka dB farq batata hai
    gala kitna khula/kasa hua hai — aam bol-chaal mein ye -5 se +12 dB
    ke beech rehta hai; isse bahut bahar ya hamesha ek jaisa rehna
    synthetic awaaz ki taraf ishara hai.
    """
    mag = feat["stft_mag"]
    f0 = feat["f0"]
    voiced = feat["voiced"]
    sr = feat["sr"]
    idx = np.where(voiced)[0]
    if len(idx) < 3:
        return _neutral("voiced frames bahut kam — harmonics nahi nape")

    diffs = []
    for t in idx[:40]:  # zyada se zyada 40 frames
        if f0[t] <= 0:
            continue
        b1 = int(round(f0[t] * N_FFT / sr))
        b2 = int(round(2 * f0[t] * N_FFT / sr))
        if b2 >= mag.shape[0] or mag[b1, t] < 1e-6:
            continue
        diffs.append(20 * np.log10(mag[b1, t] / (mag[b2, t] + 1e-12)))
    if len(diffs) < 3:
        return _neutral("H1/H2 harmonics nahi mile")
    h1_h2 = float(np.median(diffs))
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    score = _band_score(h1_h2, good_lo=-5.0, good_hi=12.0,
                        bad_lo=-20.0, bad_hi=25.0)
    return _layer_result(
        score, 50,
        f"H1-H2 {h1_h2:.1f} dB (median, voiced frames)")


# ---------------------------------------------------------------------------
# Layer 7 — Breathing/Glottal
# ---------------------------------------------------------------------------


def layer_breathing_glottal(feat: dict) -> dict:
    """Saans lene ki khamoshi (pause) ka pattern.

    Ek line mein: bolte waqt insaan saans lene ke liye chhoti-chhoti
    khamoshi leta hai — clip ka 5-35% hissa aisi khamoshi mein ho to
    natural lagta hai; bilkul bina ruke bolna ya bahut zyada khamoshi
    shaq wala hai.

    IMAANDAAR NOTE: ye layer sirf pause (saans) ka pattern naapta hai.
    Glottal pulse ki asli shape (glottal flow) ka analysis ismein NAHI
    hai — uske liye inverse filtering / EGG signal chahiye hota hai,
    jo sirf audio file se nahi milta. Isliye layer ka naam poora rakha
    hai, lekin kaam sirf breathing-pause ka hai.
    """
    frame_rms = feat["frame_rms"]
    duration = feat["duration_seconds"]
    if duration < 0.5:
        return _neutral("clip bahut chhota — saans ka pattern nahi banta")
    median_rms = np.median(frame_rms) + 1e-12
    pause_frac = float(np.mean(frame_rms < 0.15 * median_rms))
    if pause_frac <= 0.0:
        score = 45.0  # bina ruke bolna — shaq wala, par 0 nahi (chhota
        # clip bhi ho sakta hai, isliye neutral ke paas)
    elif pause_frac <= 0.05:
        score = 45.0 + 55.0 * (pause_frac / 0.05)
    elif pause_frac <= 0.35:
        score = 100.0
    elif pause_frac <= 0.6:
        score = 100.0 - 70.0 * (pause_frac - 0.35) / 0.25
    else:
        score = 30.0
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    return _layer_result(
        score, 50,
        f"pause fraction {pause_frac * 100:.0f}% (khamoshi wale frames)")


# ---------------------------------------------------------------------------
# Layer 8 — Spectro Turbulence
# ---------------------------------------------------------------------------


def layer_spectro_turbulence(feat: dict) -> dict:
    """Spectrogram ka frame-to-frame badalna.

    Ek line mein: asli awaaz ka spectrogram har frame mein thoda-thoda
    badalta rehta hai (natural turbulence); bilkul static spectrogram
    (vocoder ne zyada smooth kar diya) ya bahut chaotically badalta
    hua spectrogram — dono shaq wale hain.
    """
    mel_db = feat["mel_db"]
    if mel_db.shape[1] < 5:
        return _neutral("frames bahut kam — turbulence nahi naapa")
    flux = float(np.mean(np.abs(np.diff(mel_db, axis=1))))
    # INITIAL thresholds — ASVspoof 2019 par calibrate karna baaki hai.
    score = _band_score(flux, good_lo=2.0, good_hi=10.0,
                        bad_lo=0.5, bad_hi=20.0)
    return _layer_result(
        score, 50,
        f"spectral flux {flux:.2f} dB (frame-to-frame badlaav)")


# ---------------------------------------------------------------------------
# Sab layers ek saath
# ---------------------------------------------------------------------------

LAYER_NAMES = [
    "Pitch Jitter",
    "Formant Drift",
    "Spectral Symmetry",
    "Phase Coupling",
    "Noise Distribution",
    "H1-H2 Ratio",
    "Breathing/Glottal",
    "Spectro Turbulence",
]

_LAYER_FUNCS = [
    layer_pitch_jitter,
    layer_formant_drift,
    layer_spectral_symmetry,
    layer_phase_coupling,
    layer_noise_distribution,
    layer_h1_h2_ratio,
    layer_breathing_glottal,
    layer_spectro_turbulence,
]


def run_physics_layers(clean_wav_path: str) -> dict:
    """Ek Phase 1 wali 16kHz wav file par 8 physics layers chalao.

    Returns: summary dict (JSON mein bhejne layak) — har layer ka
    score/passed/detail, layers ki list, aur kul mila kar mean score
    + kitne layers pass hue. Koi file save nahi karta.
    """
    y, sr = librosa.load(clean_wav_path, sr=TARGET_SR, mono=True)
    too_short = len(y) < int(0.1 * sr)
    silent = float(np.sqrt(np.mean(y ** 2))) < 1e-6
    voiced_fraction = 0.0

    if too_short:
        # 0.1 second se chhota clip — kuch naapna bekaar hai
        layers = [
            {"layer_name": name, **_neutral("clip bahut chhota (<0.1s)")}
            for name in LAYER_NAMES
        ]
    elif silent:
        # Poori khamoshi — f0/spectrum kuch nahi milega
        layers = [
            {"layer_name": name, **_neutral("audio mein khamoshi hai")}
            for name in LAYER_NAMES
        ]
    else:
        feat = _compute_features(y, sr)
        voiced_fraction = round(float(feat["voiced_fraction"]), 3)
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
        "voiced_fraction": voiced_fraction,
        "layers": layers,
        "mean_score": round(float(np.mean(scores)), 1),
        "passed_count": int(sum(1 for layer in layers if layer["passed"])),
        "total_layers": len(layers),
    }

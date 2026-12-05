"""PhonoGuard — Implementation Phase 5: Risk Engine (Green/Yellow/Red).

Phase 4 ke baad ka agla step. Phase 1/2/3/4 ki files ko chhede bina, is
file ko `backend/app/` mein daal do — ye physics_layers.py (8 layers)
aur ml_layers.py (3 layers) ko mila kar ek hi faisla banata hai.

11 layers poore hain — ab pehli baar unka MATLAB banta hai:
  - human_score (0-100): 11 layers ke scores ka ausat (mean).
    100 = bilkul insani awaaz jaisa, 0 = bahut shaq wala.
  - risk_score (0-100): 100 - human_score. Zyada risk = zyada shaq.
  - risk_band: risk_score se — Green (0-39), Yellow (40-69), Red (70-100).

BAHUT ZAROORI — combination rule aur thresholds ke baare mein:
  Neeche likha rule INITIAL / PROPOSED hai — 11 layers ka seedha ausat
  (har layer ka barabar wazan) aur band ki seemayein (40 aur 70) kitaabon
  aur aam taur par jaani jaane waali ranges se liye gaye hain, inhe
  ASVspoof 2019 dataset par test karke calibrate karna BAAKI hai. Inhe
  "proven", "trained" ya "final" mat samjho. Koi band "ye fake hai" ya
  "ye asli hai" nahi kehta — ye sirf risk ka ishara hai:
    - Green = kam risk, Yellow = beech ka risk, Red = zyada risk.
    - human_score 45-55 ke beech ho to result ANISHCHIT hai — note mein
      saaf likha hai, akele is par faisla mat karo.
  Asli calibration ke baad wazan (weights) aur seemayein badal sakti
  hain — tab tak ye pehla kaam karne wala version hai.

Kya NAHI karta hai:
  - Koi FIR file nahi karta — FIR-style PDF report fir_report.py
    banata hai, aur woh bhi official FIR nahi hai.
  - Database nahi badalta, koi file save nahi karta (sirf hisaab).
  - Caller ka IP / location / registered name nahi nikaalta — ek
    aam app ye kar hi nahi sakti, aur ye code aisa kuch karta bhi nahi.

Nayi dependency: koi nahi. Sirf `physics_layers` + `ml_layers` istemal
karta hai (numpy/librosa/scikit-learn unke andar pehle se hain).
"""

try:
    # FastAPI app ke andar (package ki tarah) chal raha hai
    from .physics_layers import run_physics_layers
    from .ml_layers import run_ml_layers
except ImportError:
    # Test ya seedha script ki tarah (backend/app/ sys.path par hai)
    from physics_layers import run_physics_layers
    from ml_layers import run_ml_layers

# INITIAL / PROPOSED band boundaries — ASVspoof 2019 par calibrate karna
# baaki hai. Risk score 0-100 hai: 0 = koi shaq nahi, 100 = poora shaq.
RISK_GREEN_MAX = 39   # risk 0-39  -> Green (kam risk)
RISK_YELLOW_MAX = 69  # risk 40-69 -> Yellow (beech ka risk)
# risk 70-100 -> Red (zyada risk)

# Human score iske beech ho to result anishchit hai — 50 ke aas-paas ka
# matlab hai layers aapas mein sehmat nahi hain.
UNCERTAIN_LO = 45.0
UNCERTAIN_HI = 55.0


def risk_band_for(risk_score: float) -> str:
    """Risk score (0-100) ko band mein badlo — Green / Yellow / Red.

    Seemayein INITIAL / PROPOSED hain — calibrate karna baaki hai.
    """
    if risk_score <= RISK_GREEN_MAX:
        return "Green"
    if risk_score <= RISK_YELLOW_MAX:
        return "Yellow"
    return "Red"


def _make_note(human_score: float, risk_band: str) -> str:
    """Verdict ke saath ek imaandaar note — Hinglish mein.

    Anishchit zone (human_score 45-55) mein note saaf kehta hai ke
    result par akele faisla mat karo.
    """
    if UNCERTAIN_LO <= human_score <= UNCERTAIN_HI:
        return (
            f"Anishchit result — human score {human_score} 50 ke paas hai, "
            "matlab layers aapas mein sehmat nahi hain. Akele is par "
            "faisla mat karo — dobara recording lo ya doosri jaanch karo."
        )
    if risk_band == "Green":
        return (
            "Kam risk — zyada layers insani jaisi boli ki taraf ishara "
            "karte hain. Phir bhi ye saboot nahi hai; akele is par "
            "kisi ko sahi mat kaho."
        )
    if risk_band == "Yellow":
        return (
            "Beech ka risk — kuch layers shaq wala ishara dete hain. "
            "Faisla karne se pehle dobara recording ya doosri jaanch karo."
        )
    return (
        "Zyada risk — zyada layers machine jaisi khaasiyat dikhate hain. "
        "Phir bhi ye saboot nahi hai — scores INITIAL calibration par "
        "hain, akele is par kisi ko doshi mat kaho."
    )


def run_full_analysis(clean_wav_path: str) -> dict:
    """Ek Phase 1 wali 16kHz wav file par 11 layers + risk band chalao.

    Returns: summary dict (JSON mein bhejne layak) — human_score,
    risk_score, risk_band, 11 layers (har ek mein "origin":
    "physics"/"ml"), passed_count, total_layers (11), aur note.
    Koi file save nahi karta, database nahi badalta.
    """
    physics = run_physics_layers(clean_wav_path)
    ml = run_ml_layers(clean_wav_path)

    layers = []
    for layer in physics["layers"]:
        layers.append({**layer, "origin": "physics"})
    for layer in ml["layers"]:
        layers.append({**layer, "origin": "ml"})

    scores = [layer["score"] for layer in layers]
    human_score = round(float(sum(scores) / len(scores)), 1)
    risk_score = round(100.0 - human_score, 1)
    risk_band = risk_band_for(risk_score)

    return {
        "duration_seconds": physics["duration_seconds"],
        "sample_rate": physics["sample_rate"],
        "human_score": human_score,
        "risk_score": risk_score,
        "risk_band": risk_band,
        "layers": layers,
        "passed_count": int(sum(1 for layer in layers if layer["passed"])),
        "total_layers": len(layers),
        "note": _make_note(human_score, risk_band),
    }

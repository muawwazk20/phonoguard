"""Phase 5 risk engine + FIR report ka test — synthetic audio se, bina mic ke.

Banata hai 2 tarah ki awaaz (dono 2 second, 16kHz):
  1. STABLE (insani jaisi): 440 Hz sine + halka natural vibrato
     (+-6 Hz, 5 Hz) + halka noise — Phase 3/4 wale test jaisi hi.
  2. UNSTABLE (machine jaisi): sine jiski frequency har ~50ms mein
     achanak jump karti hai (300-600 Hz) + tez noise.

Phir check karta hai:
  1. run_full_analysis dono signal par — 11 layers (8 physics + 3 ML,
     origin sahi), risk_score 0-100, band Green/Yellow/Red mein se ek,
     human_score + risk_score == 100, note khaali nahi.
  2. Band ki seemayein — risk_band_for() ko seedha 0/39/40/69/70/100
     dekar check: 0 aur 39 Green, 40 aur 69 Yellow, 70 aur 100 Red.
  3. build_fir_report ek asli PDF banata hai — file "%PDF" se shuru
     hoti hai aur size kaafi bada hai (khaali nahi).
  4. Edge case crash nahi karta: poori khamoshi (0.5s) — 11 layers,
     sab scores 0-100.

IMAANDAAR NOTE: ye test sirf ye check karta hai ke code chalta hai,
band ki seemayein sahi hain, aur PDF banti hai. Ye NAHI kehta ke
detection sahi hai — aur isiliye synthetic tones ke liye kisi khaas
band ka assert NAHI hai: shuddh sine asli boli nahi hai, uske scores
ka fake/real se koi matlab nahi. Asli accuracy sirf ASVspoof 2019 par
test karke pata chalegi.

Chalao (backend/ folder se, venv mein librosa/soundfile/reportlab
ke saath):
    python test_risk_engine.py
"""

import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))
from risk_engine import risk_band_for, run_full_analysis  # noqa: E402
from fir_report import build_fir_report  # noqa: E402

SR = 16000
STABLE_WAV = "test-stable.wav"
UNSTABLE_WAV = "test-unstable.wav"
SILENCE_WAV = "test-silence.wav"
FIR_PDF = "test-fir-report.pdf"

EXPECTED_NAMES = [
    "Pitch Jitter",
    "Formant Drift",
    "Spectral Symmetry",
    "Phase Coupling",
    "Noise Distribution",
    "H1-H2 Ratio",
    "Breathing/Glottal",
    "Spectro Turbulence",
    "Entropy",
    "Dynamics",
    "Manifold Distance",
]


def make_stable(path: str) -> None:
    """440 Hz sine + halka vibrato + halka noise (insani jaisi)."""
    rng = np.random.default_rng(7)  # fixed seed — har baar ek jaisa test
    t = np.arange(SR * 2) / SR
    vibrato = 6 * np.sin(2 * np.pi * 5 * t)  # +-6 Hz, 5 Hz par
    freq = 440 + vibrato
    phase = 2 * np.pi * np.cumsum(freq) / SR
    y = 0.5 * np.sin(phase)
    y += 0.02 * rng.standard_normal(len(y)).astype(np.float32)
    sf.write(path, y.astype(np.float32), SR)


def make_unstable(path: str) -> None:
    """Har ~50ms mein frequency jump + tez noise (machine jaisi)."""
    rng = np.random.default_rng(11)
    t = np.arange(SR * 2) / SR
    # Har 50ms ke block mein nayi random frequency
    block = (t * 20).astype(int)
    freqs = rng.uniform(300, 600, size=block.max() + 1)
    freq = freqs[block]
    phase = 2 * np.pi * np.cumsum(freq) / SR
    y = 0.5 * np.sin(phase)
    y += 0.15 * rng.standard_normal(len(y)).astype(np.float32)
    sf.write(path, y.astype(np.float32), SR)


def check_results(results: dict, label: str) -> dict:
    """Full analysis ka jawab sahi shape mein hai ya nahi — dict wapas do."""
    assert len(results["layers"]) == 11, (
        f"{label}: {len(results['layers'])} layers, 11 expected")
    names = [layer["layer_name"] for layer in results["layers"]]
    assert names == EXPECTED_NAMES, (
        f"{label}: layer ke naam galat: {names}")
    origins = [layer["origin"] for layer in results["layers"]]
    assert origins == ["physics"] * 8 + ["ml"] * 3, (
        f"{label}: origin galat: {origins}")
    for layer in results["layers"]:
        assert 0 <= layer["score"] <= 100, (
            f"{label}: {layer['layer_name']} score {layer['score']} "
            f"0-100 ke bahar")
        assert isinstance(layer["passed"], bool), (
            f"{label}: {layer['layer_name']} passed bool nahi hai")
        assert layer["detail"], (
            f"{label}: {layer['layer_name']} detail khaali hai")
    assert 0 <= results["human_score"] <= 100, (
        f"{label}: human_score {results['human_score']} 0-100 ke bahar")
    assert 0 <= results["risk_score"] <= 100, (
        f"{label}: risk_score {results['risk_score']} 0-100 ke bahar")
    assert round(results["human_score"] + results["risk_score"], 1) == 100.0, (
        f"{label}: human + risk = "
        f"{results['human_score'] + results['risk_score']}, 100 expected")
    assert results["risk_band"] in ("Green", "Yellow", "Red"), (
        f"{label}: band galat: {results['risk_band']}")
    assert results["total_layers"] == 11, (
        f"{label}: total_layers {results['total_layers']}, 11 expected")
    assert results["note"], f"{label}: note khaali hai"
    print(f"PASS: {label} — 11 layers, human {results['human_score']}, "
          f"risk {results['risk_score']} ({results['risk_band']}), "
          f"passed {results['passed_count']}/11")
    for layer in results["layers"]:
        print(f"      {layer['layer_name']:<20} [{layer['origin']:<7}] "
              f"score {layer['score']:>5}  passed={layer['passed']}")
    print(f"      note: {results['note']}")
    return results


def main() -> None:
    make_stable(STABLE_WAV)
    make_unstable(UNSTABLE_WAV)

    stable = run_full_analysis(STABLE_WAV)
    unstable = run_full_analysis(UNSTABLE_WAV)
    check_results(stable, "STABLE (insani jaisi)")
    check_results(unstable, "UNSTABLE (machine jaisi)")

    # Band ki seemayein — seedha risk_band_for() par, bina audio ke.
    # Synthetic tones par koi band assert NAHI hai (docstring dekho).
    for score, expected in [(0, "Green"), (39, "Green"), (40, "Yellow"),
                            (69, "Yellow"), (70, "Red"), (100, "Red")]:
        got = risk_band_for(score)
        assert got == expected, (
            f"band galat: risk {score} -> {got}, {expected} expected")
    print("PASS: band boundaries sahi — 0/39 Green, 40/69 Yellow, "
          "70/100 Red")

    # FIR-style PDF — asli PDF banti hai ya nahi.
    meta = {
        "filename": "test-stable.wav",
        "audio_id": "00000000-0000-0000-0000-000000000000",
        "file_hash": "a" * 64,
        "duration_seconds": stable["duration_seconds"],
    }
    out = build_fir_report(stable, meta, FIR_PDF)
    assert os.path.exists(out), "PDF file bani hi nahi"
    with open(out, "rb") as f:
        head = f.read(5)
        f.seek(0)
        data = f.read()
    assert head == b"%PDF-", f"PDF header galat: {head!r}"
    assert len(data) > 2000, f"PDF bahut chhoti: {len(data)} bytes"
    print(f"PASS: FIR-style PDF bani — {out}, {len(data)} bytes, "
          "%PDF header sahi")

    # Edge case — khamoshi (0.5s) crash nahi karni chahiye
    sf.write(SILENCE_WAV, np.zeros(int(SR * 0.5), dtype=np.float32), SR)
    silence = run_full_analysis(SILENCE_WAV)
    assert len(silence["layers"]) == 11, (
        f"khamoshi: {len(silence['layers'])} layers, 11 expected")
    assert all(0 <= layer["score"] <= 100
               for layer in silence["layers"])
    print("PASS: khamoshi (0.5s) — crash nahi, 11 layers, sab scores 0-100")

    print("\nPhase 5 risk engine + FIR report — ALL TESTS PASSED")


if __name__ == "__main__":
    main()

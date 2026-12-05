"""Phase 4 ML layers ka test — synthetic audio se, bina mic ke.

Banata hai 2 tarah ki awaaz (dono 2 second, 16kHz):
  1. STABLE (insani jaisi): 440 Hz sine + halka natural vibrato
     (+-6 Hz, 5 Hz) + halka noise. Sur dheere badalta hai — ek hi
     jagah tika rehta hai, isliye spectrum jammi hui (low entropy)
     aur energy bilkul flat hoti hai.
  2. UNSTABLE (machine jaisi): sine jiski frequency har ~50ms mein
     achanak jump karti hai (300-600 Hz) + tez noise. Spectrum
     bikhra hua (zyada entropy) aur centre se door hota hai.

Phir check karta hai:
  1. Har layer dono signal par chalti hai — score 0-100 mein, passed
     bool hai, detail khaali nahi.
  2. Stable signal ka Manifold Distance score, unstable se kam nahi
     hota — steady tone speech centre ke zyada paas hota hai, jumps
     + tez noise wala signal door hota hai. (Sirf isi layer par
     direction check hai — Entropy aur Dynamics par nahi, neeche dekho.)
  3. Edge cases crash nahi karte: poori khamoshi (0.5s) aur bahut
     chhota clip (0.05s) — sab scores 0-100 mein aate hain.

IMAANDAAR NOTE: ye test sirf ye check karta hai ke code chalta hai
aur scores samajhdari se badalte hain. Ye NAHI kehta ke detection
sahi hai — asli accuracy sirf ASVspoof 2019 par test karke pata
chalegi (Phase 4 ke agle step / Phase 5 ke baad).
  - Entropy par direction check ISLIYE nahi hai: shuddh sine ki
    entropy (0.13) jumps+wale signal (0.39) se kam hoti hai — tone
    par entropy ulta behave karta hai, kyunki sine asli boli nahi hai.
  - Dynamics par direction check ISLIYE nahi hai: dono synthetic
    signals ki energy lagbhag flat hoti hai (CV ~0.05, dynamic range
    ~0.6 dB) — dono ka score ~0 aata hai, barabar. Asli boli mein
    dynamics tab dikhega jab syllables/pauses honge, jo sine mein
    hote hi nahi.

Chalao (backend/ folder se, venv mein librosa/soundfile ke saath):
    python test_ml_layers.py
"""

import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))
from ml_layers import LAYER_NAMES, run_ml_layers  # noqa: E402

SR = 16000
STABLE_WAV = "test-stable.wav"
UNSTABLE_WAV = "test-unstable.wav"
SILENCE_WAV = "test-silence.wav"
SHORT_WAV = "test-short.wav"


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
    """Har layer ka jawab sahi shape mein hai ya nahi — dict wapas do."""
    assert len(results["layers"]) == 3, (
        f"{label}: {len(results['layers'])} layers, 3 expected")
    names = [layer["layer_name"] for layer in results["layers"]]
    assert names == LAYER_NAMES, f"{label}: layer ke naam galat: {names}"
    by_name = {}
    for layer in results["layers"]:
        assert 0 <= layer["score"] <= 100, (
            f"{label}: {layer['layer_name']} score {layer['score']} "
            f"0-100 ke bahar")
        assert isinstance(layer["passed"], bool), (
            f"{label}: {layer['layer_name']} passed bool nahi hai")
        assert layer["detail"], (
            f"{label}: {layer['layer_name']} detail khaali hai")
        by_name[layer["layer_name"]] = layer["score"]
    print(f"PASS: {label} — 3 layers, sab scores 0-100, "
          f"mean {results['mean_score']}, "
          f"passed {results['passed_count']}/3")
    for layer in results["layers"]:
        print(f"      {layer['layer_name']:<20} "
              f"score {layer['score']:>5}  passed={layer['passed']}")
    return by_name


def main() -> None:
    make_stable(STABLE_WAV)
    make_unstable(UNSTABLE_WAV)

    stable = run_ml_layers(STABLE_WAV)
    unstable = run_ml_layers(UNSTABLE_WAV)
    stable_scores = check_results(stable, "STABLE (insani jaisi)")
    unstable_scores = check_results(unstable, "UNSTABLE (machine jaisi)")

    # Direction check — sirf Manifold Distance par, jahan direction
    # pakki hai (steady tone centre ke paas, jumps+noise wala door).
    # Entropy aur Dynamics par check nahi — docstring mein wajah likhi hai.
    assert stable_scores["Manifold Distance"] >= \
        unstable_scores["Manifold Distance"], (
        f"manifold direction galat: stable "
        f"{stable_scores['Manifold Distance']} < unstable "
        f"{unstable_scores['Manifold Distance']}")
    print(f"PASS: Manifold Distance direction sahi — stable "
          f"{stable_scores['Manifold Distance']} >= unstable "
          f"{unstable_scores['Manifold Distance']}")

    # Edge cases — crash nahi hona chahiye
    sf.write(SILENCE_WAV, np.zeros(int(SR * 0.5), dtype=np.float32), SR)
    silence = run_ml_layers(SILENCE_WAV)
    assert all(0 <= layer["score"] <= 100 for layer in silence["layers"])
    print("PASS: khamoshi (0.5s) — crash nahi, sab scores 0-100")
    sf.write(SHORT_WAV, np.sin(2 * np.pi * 440 * np.arange(int(SR * 0.05))
                                / SR).astype(np.float32), SR)
    short = run_ml_layers(SHORT_WAV)
    assert all(0 <= layer["score"] <= 100 for layer in short["layers"])
    print("PASS: bahut chhota clip (0.05s) — crash nahi, sab scores 0-100")

    print("\nPhase 4 ML layers — ALL TESTS PASSED")


if __name__ == "__main__":
    main()

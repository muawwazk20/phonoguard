"""Phase 3 physics layers ka test — synthetic audio se, bina mic ke.

Banata hai 2 tarah ki awaaz (dono 2 second, 16kHz):
  1. STABLE (insani jaisi): 440 Hz sine + halka natural vibrato
     (+-6 Hz, 5 Hz) + halka noise. Sur dheere badalta hai, phase
     locked rehta hai — jitter aur phase coupling mein achha score
     milna chahiye.
  2. UNSTABLE (machine jaisi): sine jiski frequency har ~50ms mein
     achanak jump karti hai (300-600 Hz) + tez noise. Sur be-tarteeb
     hai, phase tootta hai — jitter aur phase coupling mein kharab
     score milna chahiye.

Phir check karta hai:
  1. Har layer dono signal par chalti hai — score 0-100 mein, passed
     bool hai, detail khaali nahi.
  2. Stable signal ka Pitch Jitter aur Phase Coupling score, unstable
     se kam nahi hota (direction sahi hai).
  3. Edge cases crash nahi karte: poori khamoshi (0.5s) aur bahut
     chhota clip (0.05s) — sab scores 0-100 mein aate hain.

IMAANDAAR NOTE: ye test sirf ye check karta hai ke code chalta hai
aur scores samajhdari se badalte hain. Ye NAHI kehta ke detection
sahi hai — asli accuracy sirf ASVspoof 2019 par test karke pata
chalegi (Phase 4/5 ke baad).

Chalao (backend/ folder se, venv mein librosa/soundfile ke saath):
    python test_physics_layers.py
"""

import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))
from physics_layers import LAYER_NAMES, run_physics_layers  # noqa: E402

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
    assert len(results["layers"]) == 8, (
        f"{label}: {len(results['layers'])} layers, 8 expected")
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
    print(f"PASS: {label} — 8 layers, sab scores 0-100, "
          f"mean {results['mean_score']}, "
          f"passed {results['passed_count']}/8")
    for layer in results["layers"]:
        print(f"      {layer['layer_name']:<20} "
              f"score {layer['score']:>5}  passed={layer['passed']}")
    return by_name


def main() -> None:
    make_stable(STABLE_WAV)
    make_unstable(UNSTABLE_WAV)

    stable = run_physics_layers(STABLE_WAV)
    unstable = run_physics_layers(UNSTABLE_WAV)
    stable_scores = check_results(stable, "STABLE (insani jaisi)")
    unstable_scores = check_results(unstable, "UNSTABLE (machine jaisi)")

    # Direction check — sirf un layers par jahan direction pakki hai
    assert stable_scores["Pitch Jitter"] >= unstable_scores["Pitch Jitter"], (
        f"jitter direction galat: stable "
        f"{stable_scores['Pitch Jitter']} < unstable "
        f"{unstable_scores['Pitch Jitter']}")
    print(f"PASS: Pitch Jitter direction sahi — stable "
          f"{stable_scores['Pitch Jitter']} >= unstable "
          f"{unstable_scores['Pitch Jitter']}")
    assert stable_scores["Phase Coupling"] >= \
        unstable_scores["Phase Coupling"], (
        f"phase direction galat: stable "
        f"{stable_scores['Phase Coupling']} < unstable "
        f"{unstable_scores['Phase Coupling']}")
    print(f"PASS: Phase Coupling direction sahi — stable "
          f"{stable_scores['Phase Coupling']} >= unstable "
          f"{unstable_scores['Phase Coupling']}")

    # Edge cases — crash nahi hona chahiye
    sf.write(SILENCE_WAV, np.zeros(int(SR * 0.5), dtype=np.float32), SR)
    silence = run_physics_layers(SILENCE_WAV)
    assert all(0 <= layer["score"] <= 100 for layer in silence["layers"])
    print("PASS: khamoshi (0.5s) — crash nahi, sab scores 0-100")
    sf.write(SHORT_WAV, np.sin(2 * np.pi * 440 * np.arange(int(SR * 0.05))
                                / SR).astype(np.float32), SR)
    short = run_physics_layers(SHORT_WAV)
    assert all(0 <= layer["score"] <= 100 for layer in short["layers"])
    print("PASS: bahut chhota clip (0.05s) — crash nahi, sab scores 0-100")

    print("\nPhase 3 physics layers — ALL TESTS PASSED")


if __name__ == "__main__":
    main()

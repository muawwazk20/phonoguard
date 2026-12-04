"""Phase 2 pipeline ka test — synthetic audio se, bina mic ke.

Banata hai: 2 second ka wav — pehla second 440 Hz sine + white noise,
doosra second sirf white noise. Phir check karta hai:
  1. Pipeline chalti hai aur denoised wav + spectrogram .npy banta hai.
  2. Spectrogram ki shape (128 mel bands, frames) sahi hai.
  3. Noise-only hisse ki RMS kam hoti hai (shor ghata).
  4. Sine wale hisse mein 440 Hz abhi bhi dominant frequency hai
     (awaaz bachi rahi, sirf shor gaya).

Chalao (backend/ folder se, venv mein librosa/soundfile ke saath):
    python test_pipeline.py
"""

import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))
from audio_pipeline import (  # noqa: E402
    TARGET_SR, basic_stats, mel_spectrogram_db, reduce_noise, run_pipeline,
)

SR = TARGET_SR
TEST_WAV = "test-synthetic.wav"


def make_test_wav(path: str) -> np.ndarray:
    rng = np.random.default_rng(42)  # fixed seed — har baar ek jaisa test
    t = np.arange(SR * 2) / SR
    y = np.zeros(SR * 2, dtype=np.float32)
    y[:SR] = 0.5 * np.sin(2 * np.pi * 440 * t[:SR])  # pehla second: sine
    y += 0.15 * rng.standard_normal(SR * 2).astype(np.float32)  # dono mein noise
    sf.write(path, y, SR)
    return y


def dominant_freq(segment: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment))))
    freqs = np.fft.rfftfreq(len(segment), 1 / SR)
    return float(freqs[int(np.argmax(spectrum))])


def main() -> None:
    y_orig = make_test_wav(TEST_WAV)
    y_clean = reduce_noise(y_orig, SR)

    # 1. Noise-only (doosra second) ki RMS kam honi chahiye
    rms_noise_before = float(np.sqrt(np.mean(y_orig[SR:] ** 2)))
    rms_noise_after = float(np.sqrt(np.mean(y_clean[SR:] ** 2)))
    noise_drop_pct = 100 * (1 - rms_noise_after / rms_noise_before)
    assert rms_noise_after < 0.7 * rms_noise_before, (
        f"shor kam nahi hua: {rms_noise_before:.4f} -> {rms_noise_after:.4f}")
    print(f"PASS: noise-only RMS {rms_noise_before:.4f} -> "
          f"{rms_noise_after:.4f} ({noise_drop_pct:.0f}% kam)")

    # 2. Sine wale hisse mein 440 Hz abhi bhi dominant hai
    freq = dominant_freq(y_clean[:SR])
    assert abs(freq - 440) < 15, f"dominant freq {freq} Hz, 440 expected"
    print(f"PASS: sine hissa bacha raha — dominant freq {freq:.0f} Hz")

    # 3. Spectrogram shape + stats
    spec = mel_spectrogram_db(y_clean, SR)
    assert spec.shape[0] == 128, f"mel bands {spec.shape[0]}, 128 expected"
    assert spec.shape[1] > 20, f"frames {spec.shape[1]} bahut kam"
    print(f"PASS: mel spectrogram shape {spec.shape}, "
          f"dB range {spec.min():.1f}..{spec.max():.1f}")
    stats = basic_stats(y_clean, SR)
    assert stats["duration_seconds"] == 2.0
    print(f"PASS: stats {stats}")

    # 4. Poori pipeline — files banti hain
    summary = run_pipeline(TEST_WAV, out_dir="uploads")
    assert os.path.exists(summary["denoised_wav"])
    assert os.path.exists(summary["spectrogram_npy"])
    print(f"PASS: run_pipeline summary {summary}")
    print("\nPhase 2 pipeline — ALL TESTS PASSED")


if __name__ == "__main__":
    main()

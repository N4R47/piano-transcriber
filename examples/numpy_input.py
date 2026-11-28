"""Example: transcribe an in-memory NumPy waveform."""

import numpy as np
from piano_transcriber import PianoTranscriber


def main() -> None:
    transcriber = PianoTranscriber(device="cpu")

    # 2.0 seconds of a 440 Hz sine wave at 44.1 kHz
    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    waveform = 0.2 * np.sin(2 * np.pi * 440.0 * t)

    result = transcriber.transcribe(waveform, sample_rate=sr)
    print(f"Notes: {len(result.notes)}, Pedals: {len(result.pedals)}")


if __name__ == "__main__":
    main()

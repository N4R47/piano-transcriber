"""Example: transcribe an in-memory NumPy waveform."""

from pathlib import Path
import numpy as np
from piano_transcriber import PianoTranscriber

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = ROOT / "poc" / "models" / "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth"


def main() -> None:
    ckpt = CHECKPOINT_PATH if CHECKPOINT_PATH.is_file() else None
    transcriber = PianoTranscriber(device="cpu", checkpoint_path=ckpt)

    # 2.0 seconds of a 440 Hz sine wave at 44.1 kHz
    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    waveform = 0.2 * np.sin(2 * np.pi * 440.0 * t)

    result = transcriber.transcribe(waveform, sample_rate=sr)
    print(f"Notes: {len(result.notes)}, Pedals: {len(result.pedals)}")


if __name__ == "__main__":
    main()

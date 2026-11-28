"""Integration and Phase 1 regression tests."""

from collections import defaultdict, deque
from pathlib import Path

from mido import MidiFile
import pytest
import torch

from piano_transcriber import NoteEvent, PedalEvent, PianoTranscriber, TranscriptionConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
AUDIO_MP3 = ROOT_DIR / "output" / "audio.mp3"
POC_CHECKPOINT = (
    ROOT_DIR / "poc" / "models" / "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth"
)
POC_FULL_CUDA_MID = ROOT_DIR / "poc" / "output" / "audio_full_cuda.mid"
POC_10S_CUDA_MID = ROOT_DIR / "poc" / "output" / "audio_10s_cuda.mid"


def _parse_midi_events(
    midi_path: Path,
) -> tuple[list[tuple[int, float, float, int]], list[tuple[float, float]]]:
    midi = MidiFile(str(midi_path))
    ticks_per_beat = midi.ticks_per_beat
    tempo = 500000
    for msg in midi.tracks[0]:
        if msg.type == "set_tempo":
            tempo = msg.tempo
            break
    ticks_per_sec = ticks_per_beat * (1_000_000 / tempo)

    t_ticks = 0
    active_notes: dict[int, deque[tuple[float, int]]] = defaultdict(deque)
    notes: list[tuple[int, float, float, int]] = []
    pedal_on: float | None = None
    pedals: list[tuple[float, float]] = []

    for msg in midi.tracks[1]:
        t_ticks += msg.time
        t_sec = t_ticks / ticks_per_sec
        if msg.type == "note_on" and msg.velocity > 0:
            active_notes[msg.note].append((t_sec, msg.velocity))
        elif (msg.type == "note_on" and msg.velocity == 0) or msg.type == "note_off":
            if active_notes[msg.note]:
                on_sec, vel = active_notes[msg.note].popleft()
                notes.append((msg.note, on_sec, t_sec, vel))
        elif msg.type == "control_change" and msg.control == 64:
            if msg.value >= 64 and pedal_on is None:
                pedal_on = t_sec
            elif msg.value < 64 and pedal_on is not None:
                pedals.append((pedal_on, t_sec))
                pedal_on = None

    notes.sort(key=lambda e: (e[1], e[0], e[2]))
    pedals.sort(key=lambda e: (e[0], e[1]))
    return notes, pedals


def _assert_matches_baseline(
    got_notes,
    got_pedals,
    base_notes,
    base_pedals,
    *,
    allow_extra_end_pedal: bool = False,
):
    assert len(got_notes) == len(base_notes)
    # Sort by quantized MIDI tick, pitch, and quantized offset tick for deterministic matching.
    got_sorted = sorted(
        got_notes,
        key=lambda n: (int(n.onset * 768), n.pitch, int(n.offset * 768)),
    )
    base_sorted = sorted(
        base_notes,
        key=lambda e: (int(e[1] * 768), e[0], int(e[2] * 768)),
    )
    for got, exp in zip(got_sorted, base_sorted):
        assert got.pitch == exp[0]
        assert abs(got.onset - exp[1]) <= 0.015
        assert abs(got.offset - exp[2]) <= 0.015
        assert abs(got.velocity - exp[3]) <= 1

    if allow_extra_end_pedal and len(got_pedals) == len(base_pedals) + 1:
        # Upstream drops an unclosed pedal held at the very end of the 10s clip (9.85s..9.99s).
        assert got_pedals[-1].onset >= 9.8
        compare_pedals = got_pedals[:-1]
    else:
        assert len(got_pedals) == len(base_pedals)
        compare_pedals = got_pedals

    for got_p, exp_p in zip(compare_pedals, base_pedals):
        assert abs(got_p.onset - exp_p[0]) <= 0.015
        assert abs(got_p.offset - exp_p[1]) <= 0.015


@pytest.mark.integration
@pytest.mark.cuda
def test_cuda_regression_and_model_reuse(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if (
        not AUDIO_MP3.is_file()
        or not POC_CHECKPOINT.is_file()
        or not POC_10S_CUDA_MID.is_file()
        or not POC_FULL_CUDA_MID.is_file()
    ):
        pytest.skip("Phase 1 baseline assets missing")

    transcriber = PianoTranscriber(device="cuda", checkpoint_path=POC_CHECKPOINT)

    # Reuse the same instance for 10s then full 90s transcription
    res_10s = transcriber.transcribe(AUDIO_MP3, duration=10.0)
    full_mid = tmp_path / "full.mid"
    res_full = transcriber.transcribe(AUDIO_MP3, output=full_mid)
    assert full_mid.is_file()

    base_10s_notes, base_10s_pedals = _parse_midi_events(POC_10S_CUDA_MID)
    _assert_matches_baseline(
        res_10s.notes,
        res_10s.pedals,
        base_10s_notes,
        base_10s_pedals,
        allow_extra_end_pedal=True,
    )

    base_full_notes, base_full_pedals = _parse_midi_events(POC_FULL_CUDA_MID)
    _assert_matches_baseline(
        res_full.notes,
        res_full.pedals,
        base_full_notes,
        base_full_pedals,
        allow_extra_end_pedal=True,
    )

    # Independently parse exported full.mid and compare directly against Phase 1 baseline MIDI
    exported_notes, exported_pedals = _parse_midi_events(full_mid)
    _assert_matches_baseline(
        [NoteEvent(pitch=p, onset=on, offset=off, velocity=v) for p, on, off, v in exported_notes],
        [PedalEvent(onset=on, offset=off) for on, off in exported_pedals],
        base_full_notes,
        base_full_pedals,
        allow_extra_end_pedal=True,
    )


@pytest.mark.integration
def test_cpu_10s_inference_and_strict_parity():
    if not AUDIO_MP3.is_file() or not POC_CHECKPOINT.is_file() or not POC_10S_CUDA_MID.is_file():
        pytest.skip("Phase 1 baseline assets missing")

    # Default config includes end-of-audio pedal fix
    transcriber = PianoTranscriber(device="cpu", checkpoint_path=POC_CHECKPOINT)
    res = transcriber.transcribe(AUDIO_MP3, duration=10.0)
    base_10s_notes, base_10s_pedals = _parse_midi_events(POC_10S_CUDA_MID)
    _assert_matches_baseline(
        res.notes,
        res.pedals,
        base_10s_notes,
        base_10s_pedals,
        allow_extra_end_pedal=True,
    )

    # Strict upstream config reproduces exact Phase 1 pedal count (3)
    strict = PianoTranscriber(
        device="cpu",
        checkpoint_path=POC_CHECKPOINT,
        config=TranscriptionConfig(fix_frame_0_pedal=False, fix_end_of_audio_pedal=False),
    )
    res_strict = strict.transcribe(AUDIO_MP3, duration=10.0)
    assert len(res_strict.pedals) == len(base_10s_pedals) == 3

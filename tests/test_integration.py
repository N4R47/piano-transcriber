"""Integration and Phase 1 regression tests using output/audio.wav."""

from collections import defaultdict, deque
from pathlib import Path

from mido import MidiFile
import pytest
import torch

from piano_transcriber import NoteEvent, PianoTranscriber, TranscriptionConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
AUDIO_WAV = ROOT_DIR / "output" / "audio.wav"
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


def _assert_notes_match_baseline(
    got_notes,
    base_notes,
    duration: float,
    *,
    max_unmatched: int = 0,
    min_offset_ratio: float = 0.80,
    offset_tol: float = 0.05,
) -> tuple[int, int]:
    assert len(got_notes) == len(base_notes)
    for got in got_notes:
        assert 21 <= got.pitch <= 108
        assert 1 <= got.velocity <= 127
        assert 0.0 <= got.onset <= got.offset <= duration

    # One-to-one matching on pitch, <=20 ms onset, and <=2 velocity.
    used = [False] * len(got_notes)
    matched = 0
    offset_within_tol = 0
    for pitch, exp_on, exp_off, exp_vel in base_notes:
        for idx, got in enumerate(got_notes):
            if (
                not used[idx]
                and got.pitch == pitch
                and abs(got.onset - exp_on) <= 0.02
                and abs(got.velocity - exp_vel) <= 2
            ):
                used[idx] = True
                matched += 1
                if abs(got.offset - exp_off) <= offset_tol:
                    offset_within_tol += 1
                break

    assert matched >= len(base_notes) - max_unmatched
    assert offset_within_tol / matched >= min_offset_ratio
    return matched, offset_within_tol


def _assert_pedals_match_baseline(
    got_pedals,
    base_pedals,
    duration: float,
    *,
    min_matched: int,
    boundary_tol: float = 0.05,
) -> int:
    for p in got_pedals:
        assert 0.0 <= p.onset <= p.offset <= duration

    used = [False] * len(got_pedals)
    matched = 0
    for exp_on, exp_off in base_pedals:
        for idx, got_p in enumerate(got_pedals):
            if (
                not used[idx]
                and abs(got_p.onset - exp_on) <= boundary_tol
                and abs(got_p.offset - exp_off) <= boundary_tol
            ):
                used[idx] = True
                matched += 1
                break

    assert matched >= min_matched
    return matched


@pytest.mark.integration
@pytest.mark.cuda
def test_cuda_regression_and_model_reuse(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if (
        not AUDIO_WAV.is_file()
        or not POC_CHECKPOINT.is_file()
        or not POC_10S_CUDA_MID.is_file()
        or not POC_FULL_CUDA_MID.is_file()
    ):
        pytest.skip("Phase 1 baseline assets missing")

    transcriber = PianoTranscriber(device="cuda", checkpoint_path=POC_CHECKPOINT)

    # Reuse the same instance for 10s then full 90s transcription
    res_10s = transcriber.transcribe(AUDIO_WAV, duration=10.0)
    full_mid = tmp_path / "full.mid"
    res_full = transcriber.transcribe(AUDIO_WAV, output=full_mid)
    assert full_mid.is_file()

    # 10s: all 35 notes must match; 2/3 baseline pedals match within 50 ms
    # (the first MP3 pedal 2.46..4.56 splits at 2.65..2.82 in PCM16 WAV).
    base_10s_notes, base_10s_pedals = _parse_midi_events(POC_10S_CUDA_MID)
    _assert_notes_match_baseline(
        res_10s.notes, base_10s_notes, res_10s.duration, max_unmatched=0
    )
    assert len(res_10s.pedals) == 5
    _assert_pedals_match_baseline(
        res_10s.pedals, base_10s_pedals, res_10s.duration, min_matched=2
    )

    # Full 90s: allow up to 2 unmatched notes (43.65s threshold split); >=34/38 pedals match.
    base_full_notes, base_full_pedals = _parse_midi_events(POC_FULL_CUDA_MID)
    _assert_notes_match_baseline(
        res_full.notes, base_full_notes, res_full.duration, max_unmatched=2
    )
    assert len(res_full.pedals) == len(base_full_pedals) == 38
    _assert_pedals_match_baseline(
        res_full.pedals, base_full_pedals, res_full.duration, min_matched=34
    )

    # Independently parse exported full.mid and verify exact MIDI round-trip
    exported_notes, exported_pedals = _parse_midi_events(full_mid)
    _assert_notes_match_baseline(
        [NoteEvent(pitch=p, onset=on, offset=off, velocity=v) for p, on, off, v in exported_notes],
        base_full_notes,
        res_full.duration,
        max_unmatched=2,
    )
    assert len(exported_pedals) == len(res_full.pedals) == 38
    for (exp_on, exp_off), got_p in zip(exported_pedals, res_full.pedals):
        assert abs(exp_on - got_p.onset) <= 0.002
        assert abs(exp_off - got_p.offset) <= 0.002


@pytest.mark.integration
def test_cpu_10s_inference_and_strict_parity():
    if not AUDIO_WAV.is_file() or not POC_CHECKPOINT.is_file() or not POC_10S_CUDA_MID.is_file():
        pytest.skip("Phase 1 baseline assets missing")

    # Default config includes end-of-audio pedal fix (captures 9.84s..9.99s pedal)
    transcriber = PianoTranscriber(device="cpu", checkpoint_path=POC_CHECKPOINT)
    res = transcriber.transcribe(AUDIO_WAV, duration=10.0)
    base_10s_notes, base_10s_pedals = _parse_midi_events(POC_10S_CUDA_MID)
    _assert_notes_match_baseline(
        res.notes, base_10s_notes, res.duration, max_unmatched=0
    )
    assert len(res.pedals) == 5
    assert res.pedals[-1].onset >= 9.8
    _assert_pedals_match_baseline(
        res.pedals, base_10s_pedals, res.duration, min_matched=2
    )

    # Strict upstream config drops the unclosed end-of-audio pedal
    strict = PianoTranscriber(
        device="cpu",
        checkpoint_path=POC_CHECKPOINT,
        config=TranscriptionConfig(fix_frame_0_pedal=False, fix_end_of_audio_pedal=False),
    )
    res_strict = strict.transcribe(AUDIO_WAV, duration=10.0)
    assert len(res_strict.pedals) == 4

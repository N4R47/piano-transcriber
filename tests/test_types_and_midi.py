"""Unit tests for result types and MIDI export."""

from mido import MidiFile

from piano_transcriber import NoteEvent, PedalEvent, TranscriptionResult


def test_save_midi_roundtrip_and_clamping(tmp_path):
    notes = (
        NoteEvent(pitch=60, onset=0.5, offset=1.0, velocity=128),
        NoteEvent(pitch=64, onset=0.5, offset=1.0, velocity=0),
    )
    pedals = (PedalEvent(onset=0.4, offset=1.0, pedal_type="sustain"),)
    result = TranscriptionResult(notes=notes, pedals=pedals, duration=1.5)

    out_path = result.save_midi(tmp_path / "test_out.mid")
    assert out_path.is_file()

    midi = MidiFile(str(out_path))
    assert len(midi.tracks) == 2

    note_ons = [m for m in midi.tracks[1] if m.type == "note_on" and m.velocity > 0]
    note_offs = [m for m in midi.tracks[1] if m.type == "note_on" and m.velocity == 0]
    cc64 = [m for m in midi.tracks[1] if m.type == "control_change" and m.control == 64]

    assert [m.velocity for m in note_ons] == [127, 1]
    assert len(note_offs) == 2
    assert [(m.value) for m in cc64] == [127, 0]

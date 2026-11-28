"""MIDI export preserving piano note and sustain pedal events."""

from pathlib import Path
from typing import Iterable

from mido import Message, MetaMessage, MidiFile, MidiTrack

from .types import NoteEvent, PedalEvent

TICKS_PER_BEAT = 384
BEATS_PER_SECOND = 2
TICKS_PER_SECOND = TICKS_PER_BEAT * BEATS_PER_SECOND  # 768 ticks/s (~1.302 ms)
MICROSECONDS_PER_BEAT = int(1_000_000 // BEATS_PER_SECOND)  # 500000 (120 BPM)


def write_midi(
    notes: Iterable[NoteEvent],
    pedals: Iterable[PedalEvent],
    path: str | Path,
    *,
    start_time: float = 0.0,
) -> Path:
    """Write NoteEvent and PedalEvent sequences to a standard 2-track MIDI file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    midi_file = MidiFile()
    midi_file.ticks_per_beat = TICKS_PER_BEAT

    track0 = MidiTrack()
    track0.append(MetaMessage("set_tempo", tempo=MICROSECONDS_PER_BEAT, time=0))
    track0.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    track0.append(MetaMessage("end_of_track", time=1))
    midi_file.tracks.append(track0)

    message_roll: list[dict] = []
    for note in notes:
        safe_vel = max(1, min(127, int(note.velocity)))
        safe_pitch = max(0, min(127, int(note.pitch)))
        message_roll.append(
            {"time": float(note.onset), "midi_note": safe_pitch, "velocity": safe_vel}
        )
        message_roll.append(
            {"time": float(note.offset), "midi_note": safe_pitch, "velocity": 0}
        )

    for pedal in pedals:
        message_roll.append(
            {"time": float(pedal.onset), "control_change": 64, "value": 127}
        )
        message_roll.append(
            {"time": float(pedal.offset), "control_change": 64, "value": 0}
        )

    # Stable sort keeps Note Off before Pedal Release when timestamps match.
    message_roll.sort(key=lambda item: item["time"])

    track1 = MidiTrack()
    previous_ticks = 0
    for msg in message_roll:
        this_ticks = int((msg["time"] - start_time) * TICKS_PER_SECOND)
        if this_ticks < 0:
            continue
        diff_ticks = max(0, this_ticks - previous_ticks)
        previous_ticks = this_ticks
        if "midi_note" in msg:
            track1.append(
                Message(
                    "note_on",
                    channel=0,
                    note=msg["midi_note"],
                    velocity=msg["velocity"],
                    time=diff_ticks,
                )
            )
        else:
            track1.append(
                Message(
                    "control_change",
                    channel=0,
                    control=msg["control_change"],
                    value=msg["value"],
                    time=diff_ticks,
                )
            )

    track1.append(MetaMessage("end_of_track", time=1))
    midi_file.tracks.append(track1)
    midi_file.save(str(out_path))
    return out_path

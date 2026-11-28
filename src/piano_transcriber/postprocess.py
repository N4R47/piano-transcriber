"""Post-processing of model outputs into NoteEvent and PedalEvent sequences."""

import math

import numpy as np
from piano_transcription_inference import config as upstream_config
from piano_transcription_inference.utilities import RegressionPostProcessor

from .types import NoteEvent, PedalEvent, TranscriptionConfig

HOP_SAMPLES = 160  # 16000 Hz / 100 fps


def trim_output_frames(
    output_dict: dict[str, np.ndarray],
    audio_samples: int,
    hop_samples: int = HOP_SAMPLES,
) -> dict[str, np.ndarray]:
    """Trim trailing zero-padding frames to match the true audio length."""
    expected_frames = max(1, math.ceil(audio_samples / hop_samples))
    return {key: val[:expected_frames] for key, val in output_dict.items()}


def _detect_pedals_with_fixes(
    frame_output: np.ndarray,
    offset_output: np.ndarray,
    offset_shift_output: np.ndarray,
    *,
    frame_threshold: float,
    frames_per_second: int,
    fix_frame_0: bool,
    fix_end_of_audio: bool,
) -> list[tuple[float, float]]:
    """Detect sustain pedal intervals with optional frame-0 and end-of-audio fixes."""
    frames_num = frame_output.shape[0]
    if frames_num == 0:
        return []

    output_tuples: list[list[float]] = []
    bgn: int | None = 0 if (fix_frame_0 and frame_output[0] >= frame_threshold) else None
    frame_disappear: int | None = None
    offset_occur: int | None = None

    for i in range(1, frames_num):
        if frame_output[i] >= frame_threshold and frame_output[i] > frame_output[i - 1]:
            if bgn is None:
                bgn = i

        if bgn is not None and i > bgn:
            if frame_output[i] <= frame_threshold and frame_disappear is None:
                frame_disappear = i

            if offset_output[i] == 1 and offset_occur is None:
                offset_occur = i

            if offset_occur is not None:
                fin = offset_occur
                output_tuples.append([bgn, fin, 0.0, float(offset_shift_output[fin])])
                bgn, frame_disappear, offset_occur = None, None, None
            elif frame_disappear is not None and i - frame_disappear >= 10:
                fin = frame_disappear
                output_tuples.append([bgn, fin, 0.0, float(offset_shift_output[fin])])
                bgn, frame_disappear, offset_occur = None, None, None

    if fix_end_of_audio and bgn is not None:
        fin = frame_disappear if frame_disappear is not None else frames_num - 1
        output_tuples.append([bgn, fin, 0.0, 0.0])

    output_tuples.sort(key=lambda pair: pair[0])
    return [
        (
            float((b + b_shift) / frames_per_second),
            float((f + f_shift) / frames_per_second),
        )
        for b, f, b_shift, f_shift in output_tuples
    ]


def postprocess_outputs(
    output_dict: dict[str, np.ndarray],
    *,
    audio_samples: int,
    actual_duration: float,
    cfg: TranscriptionConfig,
) -> tuple[tuple[NoteEvent, ...], tuple[PedalEvent, ...], dict[str, np.ndarray]]:
    """Convert raw model frame outputs into validated NoteEvent and PedalEvent tuples."""
    if cfg.trim_padding_frames:
        output_dict = trim_output_frames(output_dict, audio_samples)

    fps = upstream_config.frames_per_second
    classes_num = upstream_config.classes_num

    post_processor = RegressionPostProcessor(
        frames_per_second=fps,
        classes_num=classes_num,
        onset_threshold=cfg.onset_threshold,
        offset_threshold=cfg.offset_threshold,
        frame_threshold=cfg.frame_threshold,
        pedal_offset_threshold=cfg.pedal_offset_threshold,
    )

    if not cfg.fix_frame_0_pedal and not cfg.fix_end_of_audio_pedal:
        raw_notes, raw_pedals = post_processor.output_dict_to_midi_events(output_dict)
        pedal_pairs = [
            (float(p["onset_time"]), float(p["offset_time"]))
            for p in (raw_pedals or [])
        ]
    else:
        onset_out, onset_shift = post_processor.get_binarized_output_from_regression(
            reg_output=output_dict["reg_onset_output"],
            threshold=cfg.onset_threshold,
            neighbour=2,
        )
        offset_out, offset_shift = post_processor.get_binarized_output_from_regression(
            reg_output=output_dict["reg_offset_output"],
            threshold=cfg.offset_threshold,
            neighbour=4,
        )
        work_dict = {
            **output_dict,
            "onset_output": onset_out,
            "onset_shift_output": onset_shift,
            "offset_output": offset_out,
            "offset_shift_output": offset_shift,
        }
        note_arr = post_processor.output_dict_to_detected_notes(work_dict)
        raw_notes = post_processor.detected_notes_to_events(note_arr)

        if "reg_pedal_offset_output" in output_dict and "pedal_frame_output" in output_dict:
            pedal_off_out, pedal_off_shift = post_processor.get_binarized_output_from_regression(
                reg_output=output_dict["reg_pedal_offset_output"],
                threshold=cfg.pedal_offset_threshold,
                neighbour=4,
            )
            pedal_pairs = _detect_pedals_with_fixes(
                frame_output=output_dict["pedal_frame_output"][:, 0],
                offset_output=pedal_off_out[:, 0],
                offset_shift_output=pedal_off_shift[:, 0],
                frame_threshold=cfg.pedal_frame_threshold,
                frames_per_second=fps,
                fix_frame_0=cfg.fix_frame_0_pedal,
                fix_end_of_audio=cfg.fix_end_of_audio_pedal,
            )
        else:
            pedal_pairs = []

    notes: list[NoteEvent] = []
    for n in raw_notes:
        onset = max(0.0, min(actual_duration, float(n["onset_time"])))
        if onset >= actual_duration:
            continue
        offset = max(onset, min(actual_duration, float(n["offset_time"])))
        velocity = max(1, min(127, int(n["velocity"])))
        notes.append(
            NoteEvent(
                pitch=int(n["midi_note"]),
                onset=onset,
                offset=offset,
                velocity=velocity,
            )
        )
    notes.sort(key=lambda e: (e.onset, e.pitch, e.offset))

    pedals: list[PedalEvent] = []
    for raw_onset, raw_offset in pedal_pairs:
        onset = max(0.0, min(actual_duration, raw_onset))
        if onset >= actual_duration:
            continue
        offset = max(onset, min(actual_duration, raw_offset))
        pedals.append(PedalEvent(onset=onset, offset=offset, pedal_type="sustain"))
    pedals.sort(key=lambda e: (e.onset, e.offset))

    return tuple(notes), tuple(pedals), output_dict

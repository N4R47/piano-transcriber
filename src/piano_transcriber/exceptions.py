"""Domain exceptions for piano_transcriber."""


class PianoTranscriberError(Exception):
    """Base exception for all piano_transcriber errors."""


class AudioLoadError(PianoTranscriberError):
    """Raised when an audio file or waveform cannot be loaded or validated."""


class CheckpointError(PianoTranscriberError):
    """Raised when a model checkpoint cannot be located, verified, or safely loaded."""


class InferenceError(PianoTranscriberError):
    """Raised when model initialization or transcription inference fails."""

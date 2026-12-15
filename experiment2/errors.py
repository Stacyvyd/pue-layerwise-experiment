"""Controlled experiment stops, importable without scientific dependencies."""


class Paused(RuntimeError):
    """A budget pause is resumable and is never a completed experiment."""


class GenerationLimitReached(RuntimeError):
    """Saved partial output; the original convergence criterion was not met."""

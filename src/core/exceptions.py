from __future__ import annotations


class AnecdoteFinderError(Exception):
    """Base application exception."""


class NotConfiguredError(AnecdoteFinderError):
    """Raised when a required runtime setting is missing."""


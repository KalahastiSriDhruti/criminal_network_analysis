"""Evaluation code is the only runtime package allowed to consume separated truth data."""

from .ner import SpanPRF, exact_span_prf

__all__ = ["SpanPRF", "exact_span_prf"]

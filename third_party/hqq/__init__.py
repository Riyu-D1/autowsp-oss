"""Compatibility shim — the vendored HQQ subset moved to
``autowsp.third_party.hqq`` so it ships inside the installed package."""

from autowsp.third_party.hqq import Quantizer

__all__ = ["Quantizer"]

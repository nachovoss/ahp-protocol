"""Abstract base class for AHP telephony codec simulators."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ahp.config import SAMPLE_RATE


class BaseCodec(ABC):
    """Interface for simulated telephony/VoIP audio codecs.

    Subclasses (including future Phase 2 codecs such as AMR-WB) accept and
    return 1D float32 arrays normalized to [-1.0, 1.0].
    """

    name: str

    @abstractmethod
    def process(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        """Encode and decode ``audio`` through this codec at ``sample_rate`` Hz."""

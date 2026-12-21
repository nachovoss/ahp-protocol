"""AHP physical-layer modulation, synchronization, and FEC components."""

from __future__ import annotations

from ahp.config import SAMPLE_RATE
from ahp.phy.base import BaseModem
from ahp.phy.fec import ReedSolomonCodec
from ahp.phy.mfsk import MFSKModem
from ahp.phy.ofdm import OFDMModem

SUPPORTED_PHY_MODES: tuple[str, ...] = ("mfsk", "mfsk_fast", "ofdm_dbpsk", "ofdm_dqpsk")


def create_modem(
    phy_mode: str,
    sample_rate: int = SAMPLE_RATE,
    use_fec: bool = True,
    fec_nsym: int = 6,
) -> BaseModem:
    """Instantiate an AHP modem by mode name.

    Args:
        phy_mode: One of ``"mfsk"``, ``"mfsk_fast"``, ``"ofdm_dbpsk"``, ``"ofdm_dqpsk"``.
        sample_rate: Audio sampling rate in Hz (default 16000).
        use_fec: Enable Reed-Solomon forward error correction.
        fec_nsym: Number of RS parity symbols per block (default 6).
    """
    mode = phy_mode.lower()
    if mode in ("mfsk", "mfsk_fast"):
        return MFSKModem(mode=mode, sample_rate=sample_rate, use_fec=use_fec, fec_nsym=fec_nsym)
    if mode in ("ofdm_dbpsk", "ofdm_dqpsk"):
        return OFDMModem(mode=mode, sample_rate=sample_rate, use_fec=use_fec, fec_nsym=fec_nsym)
    raise ValueError(
        f"Unknown PHY mode {phy_mode!r}; expected one of {SUPPORTED_PHY_MODES}"
    )


__all__ = [
    "BaseModem",
    "MFSKModem",
    "OFDMModem",
    "ReedSolomonCodec",
    "SUPPORTED_PHY_MODES",
    "create_modem",
]

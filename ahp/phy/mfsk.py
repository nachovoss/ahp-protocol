"""Non-coherent M-FSK modems designed for voice-codec resilience."""

from __future__ import annotations

import numpy as np
from scipy.signal.windows import tukey

from ahp.config import SAMPLE_RATE
from ahp.phy.base import BaseModem, bits_to_bytes, bytes_to_bits, find_chirp_sync


class MFSKModem(BaseModem):
    """Non-coherent M-FSK modem supporting two configurations:

    - ``"mfsk"``: Single-tone 16-FSK across 625-2500 Hz (125 Hz orthogonal spacing,
      4 bits/symbol, 444.4 bps raw including the 1 ms guard).
    - ``"mfsk_fast"``: Dual-band 8-FSK (6 bits/symbol, 666.7 bps raw) using two
      orthogonal sub-bands inside 625-2750 Hz separated by a 375 Hz guard gap.
    """

    def __init__(
        self,
        mode: str = "mfsk",
        sample_rate: int = SAMPLE_RATE,
        use_fec: bool = True,
        fec_nsym: int = 6,
    ) -> None:
        if mode not in ("mfsk", "mfsk_fast"):
            raise ValueError(f"Unsupported MFSK mode: {mode!r}")
        super().__init__(
            name=mode,
            sample_rate=sample_rate,
            use_fec=use_fec,
            fec_nsym=fec_nsym,
        )
        self.mode = mode

        # 8 ms active symbol duration -> exact 125 Hz orthogonal bin spacing at 16 kHz.
        self.sym_samples = int(round(self.sample_rate * 0.008))
        self.sym_guard_samples = int(round(self.sample_rate * 0.001))
        self.sym_total_samples = self.sym_samples + self.sym_guard_samples
        self._window = tukey(self.sym_samples, alpha=0.15).astype(np.float64)
        self._t = np.arange(self.sym_samples, dtype=np.float64) / float(self.sample_rate)
        self._amplitude = 0.72

        if mode == "mfsk":
            self.bits_per_symbol = 4
            # 16 orthogonal tones at 125 Hz spacing in 625..2500 Hz (within 600..2850 Hz).
            self.freqs_low = np.array([625.0 + 125.0 * i for i in range(16)], dtype=np.float64)
            self.freqs_high = np.zeros(0, dtype=np.float64)
            self._tx_low = self._build_tx_bank(self.freqs_low, amp=self._amplitude)
            self._tx_high = np.zeros((0, self.sym_samples), dtype=np.float32)
            self._rx_low = self._build_rx_bank(self.freqs_low)
            self._rx_high = np.zeros((0, self.sym_samples), dtype=np.complex128)
        else:
            self.bits_per_symbol = 6
            # Lower band: 8 orthogonal tones 625..1500 Hz.
            # Upper band: 8 orthogonal tones 1875..2750 Hz (375 Hz guard gap between bands).
            self.freqs_low = np.array([625.0 + 125.0 * i for i in range(8)], dtype=np.float64)
            self.freqs_high = np.array([1875.0 + 125.0 * i for i in range(8)], dtype=np.float64)
            self._tx_low = self._build_tx_bank(self.freqs_low, amp=0.5 * self._amplitude)
            self._tx_high = self._build_tx_bank(self.freqs_high, amp=0.5 * self._amplitude)
            self._rx_low = self._build_rx_bank(self.freqs_low)
            self._rx_high = self._build_rx_bank(self.freqs_high)

    def _build_tx_bank(self, freqs: np.ndarray, amp: float) -> np.ndarray:
        phases = 2.0 * np.pi * freqs[:, None] * self._t[None, :]
        bank = amp * np.sin(phases) * self._window[None, :]
        return bank.astype(np.float32)

    def _build_rx_bank(self, freqs: np.ndarray) -> np.ndarray:
        phases = -2.0 * np.pi * freqs[:, None] * self._t[None, :]
        return np.exp(1j * phases) * self._window[None, :]

    @property
    def raw_bitrate_bps(self) -> float:
        return self.bits_per_symbol * self.sample_rate / float(self.sym_total_samples)

    def _num_symbols_for_bits(self, n_bits: int) -> int:
        if n_bits <= 0:
            return 0
        return (n_bits + self.bits_per_symbol - 1) // self.bits_per_symbol

    def estimate_duration_ms(self, num_bytes: int) -> float:
        wire_bytes = self.framer.encoded_length(num_bytes)
        n_syms = self._num_symbols_for_bits(wire_bytes * 8)
        total_samples = (
            self.lead_pad_samples
            + self.chirp.shape[0]
            + self.guard_samples
            + n_syms * self.sym_total_samples
            + self.tail_pad_samples
        )
        return float(total_samples * 1000.0 / self.sample_rate)

    def modulate(self, data: bytes) -> np.ndarray:
        wire_bytes = self.framer.encode(data)
        bits = bytes_to_bits(wire_bytes)
        n_syms = self._num_symbols_for_bits(bits.shape[0])
        if n_syms == 0:
            return self._wrap_burst(np.zeros(0, dtype=np.float32))

        padded_bits = np.zeros(n_syms * self.bits_per_symbol, dtype=np.uint8)
        padded_bits[: bits.shape[0]] = bits
        bit_matrix = padded_bits.reshape(n_syms, self.bits_per_symbol)

        wave = np.zeros(n_syms * self.sym_total_samples, dtype=np.float32)
        if self.mode == "mfsk":
            weights = np.array([8, 4, 2, 1], dtype=np.int32)
            indices = bit_matrix @ weights
            for i, idx in enumerate(indices):
                start = i * self.sym_total_samples
                wave[start : start + self.sym_samples] = self._tx_low[idx]
        else:
            weights = np.array([4, 2, 1], dtype=np.int32)
            idx_low = bit_matrix[:, :3] @ weights
            idx_high = bit_matrix[:, 3:] @ weights
            for i in range(n_syms):
                start = i * self.sym_total_samples
                wave[start : start + self.sym_samples] = (
                    self._tx_low[idx_low[i]] + self._tx_high[idx_high[i]]
                )

        return self._wrap_burst(wave)

    def _demod_symbols(self, rx: np.ndarray, data_start: int, n_syms: int) -> np.ndarray | None:
        """Demodulate ``n_syms`` consecutive M-FSK symbols starting at ``data_start``."""
        end_needed = data_start + (n_syms - 1) * self.sym_total_samples + self.sym_samples
        if n_syms == 0:
            return np.zeros(0, dtype=np.uint8)
        if data_start < 0 or end_needed > rx.shape[0]:
            return None

        segs = np.empty((n_syms, self.sym_samples), dtype=np.float64)
        for i in range(n_syms):
            start = data_start + i * self.sym_total_samples
            segs[i] = rx[start : start + self.sym_samples]

        if self.mode == "mfsk":
            mags = np.abs(segs @ self._rx_low.T)
            indices = np.argmax(mags, axis=1)
            bits = np.empty((n_syms, 4), dtype=np.uint8)
            for b in range(4):
                bits[:, b] = (indices >> (3 - b)) & 1
            return bits.reshape(-1)

        mags_low = np.abs(segs @ self._rx_low.T)
        mags_high = np.abs(segs @ self._rx_high.T)
        idx_low = np.argmax(mags_low, axis=1)
        idx_high = np.argmax(mags_high, axis=1)
        bits = np.empty((n_syms, 6), dtype=np.uint8)
        for b in range(3):
            bits[:, b] = (idx_low >> (2 - b)) & 1
            bits[:, 3 + b] = (idx_high >> (2 - b)) & 1
        return bits.reshape(-1)

    def demodulate(self, audio: np.ndarray) -> tuple[bytes, dict]:
        rx = np.asarray(audio, dtype=np.float64).reshape(-1)
        sync_found, sync_offset, _peak, snr_est_db = find_chirp_sync(rx, self.chirp)
        if not sync_found:
            return b"", self._empty_info(sync_found=False, sync_offset=-1, snr_est_db=snr_est_db)

        data_start = sync_offset + self.chirp.shape[0] + self.guard_samples
        hdr_bytes_len = self.framer.hdr_wire_bytes
        hdr_syms = self._num_symbols_for_bits(hdr_bytes_len * 8)

        hdr_bits = self._demod_symbols(rx, data_start, hdr_syms)
        if hdr_bits is None:
            return b"", self._empty_info(
                sync_found=True, sync_offset=sync_offset, snr_est_db=snr_est_db, fec_failed=True
            )

        try:
            wire_hdr = bits_to_bytes(hdr_bits, hdr_bytes_len)
            payload_len, body_wire_len, hdr_corr = self.framer.decode_header(wire_hdr)
        except ValueError:
            return b"", self._empty_info(
                sync_found=True, sync_offset=sync_offset, snr_est_db=snr_est_db, fec_failed=True
            )

        if payload_len == 0:
            return b"", self._empty_info(
                sync_found=True,
                sync_offset=sync_offset,
                snr_est_db=snr_est_db,
                fec_corrected=hdr_corr,
                fec_failed=False,
            )

        total_bytes_len = hdr_bytes_len + body_wire_len
        total_syms = self._num_symbols_for_bits(total_bytes_len * 8)
        all_bits = self._demod_symbols(rx, data_start, total_syms)
        if all_bits is None:
            return b"", self._empty_info(
                sync_found=True,
                sync_offset=sync_offset,
                snr_est_db=snr_est_db,
                fec_corrected=hdr_corr,
                fec_failed=True,
            )

        try:
            all_wire = bits_to_bytes(all_bits, total_bytes_len)
            wire_body = all_wire[hdr_bytes_len:]
            payload, body_corr = self.framer.decode_body(wire_body)
        except ValueError:
            return b"", self._empty_info(
                sync_found=True,
                sync_offset=sync_offset,
                snr_est_db=snr_est_db,
                fec_corrected=hdr_corr,
                fec_failed=True,
            )

        return payload, self._empty_info(
            sync_found=True,
            sync_offset=sync_offset,
            snr_est_db=snr_est_db,
            fec_corrected=hdr_corr + body_corr,
            fec_failed=False,
        )

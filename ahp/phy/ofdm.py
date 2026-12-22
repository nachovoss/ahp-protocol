"""Differential OFDM modems (DBPSK / DQPSK) for voice-band audio channels."""

from __future__ import annotations

import numpy as np

from ahp.config import SAMPLE_RATE
from ahp.phy.base import BaseModem, bits_to_bytes, bytes_to_bits, find_chirp_sync

# 20 active subcarrier indices inside 562.5-2812.5 Hz (df = 62.5 Hz for N_fft=256 @ 16 kHz).
_ACTIVE_BINS: np.ndarray = np.array(
    [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28, 30, 32, 34, 36, 38, 40, 42, 44, 45],
    dtype=np.int32,
)

# Deterministic pseudo-random BPSK reference phases chosen for low PAPR.
_REF_BPSK: np.ndarray = np.array(
    [1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
    dtype=np.complex128,
)

_ROT_PI_OVER_4: complex = complex(np.cos(np.pi / 4.0), np.sin(np.pi / 4.0))


class OFDMModem(BaseModem):
    """Differential OFDM modem with chirp preamble and cyclic prefix.

    - ``"ofdm_dbpsk"``: Differential BPSK across 20 subcarriers (1000 bps raw).
    - ``"ofdm_dqpsk"``: Gray-coded differential QPSK across 20 subcarriers (2000 bps raw).
    """

    def __init__(
        self,
        mode: str = "ofdm_dbpsk",
        sample_rate: int = SAMPLE_RATE,
        use_fec: bool = True,
        fec_nsym: int = 6,
    ) -> None:
        if mode not in ("ofdm_dbpsk", "ofdm_dqpsk"):
            raise ValueError(f"Unsupported OFDM mode: {mode!r}")
        super().__init__(
            name=mode,
            sample_rate=sample_rate,
            use_fec=use_fec,
            fec_nsym=fec_nsym,
        )
        self.mode = mode
        if sample_rate not in (8000, 16000):
            raise ValueError("OFDM requires 8 or 16 kHz PCM")
        self.n_fft = sample_rate * 16 // 1000
        self.n_cp = self.n_fft // 4
        self.sym_samples = self.n_fft + self.n_cp
        self.active_bins = _ACTIVE_BINS.copy()
        self.n_carriers = int(self.active_bins.shape[0])
        self.bits_per_carrier = 1 if mode == "ofdm_dbpsk" else 2
        self.bits_per_symbol = self.n_carriers * self.bits_per_carrier

        # Offset FFT start slightly before the end of CP to absorb symmetric timing jitter.
        self._rx_cp_skip = self.n_cp - self.n_fft // 32
        self._target_rms = 0.22
        self._clip_peak = 0.78

    @property
    def raw_bitrate_bps(self) -> float:
        return self.bits_per_symbol * self.sample_rate / float(self.sym_samples)

    def _num_data_symbols_for_bits(self, n_bits: int) -> int:
        if n_bits <= 0:
            return 0
        return (n_bits + self.bits_per_symbol - 1) // self.bits_per_symbol

    def estimate_duration_ms(self, num_bytes: int) -> float:
        wire_bytes = self.framer.encoded_length(num_bytes)
        n_data_syms = self._num_data_symbols_for_bits(wire_bytes * 8)
        n_total_syms = (1 + n_data_syms) if n_data_syms > 0 else 0
        total_samples = (
            self.lead_pad_samples
            + self.chirp.shape[0]
            + self.guard_samples
            + n_total_syms * self.sym_samples
            + self.tail_pad_samples
        )
        return float(total_samples * 1000.0 / self.sample_rate)

    def _ofdm_modulate_symbol(self, carrier_vals: np.ndarray) -> np.ndarray:
        """Transform frequency-domain carriers to a real time-domain OFDM symbol with CP."""
        spec = np.zeros(self.n_fft // 2 + 1, dtype=np.complex128)
        spec[self.active_bins] = carrier_vals
        time_body = np.fft.irfft(spec, n=self.n_fft)

        # Normalize RMS and apply gentle soft limiting (tanh) to keep PAPR codec-friendly.
        rms = float(np.sqrt(np.mean(time_body * time_body)))
        if rms > 1e-12:
            time_body = time_body * (self._target_rms / rms)
        time_body = self._clip_peak * np.tanh(time_body / self._clip_peak)

        with_cp = np.concatenate([time_body[-self.n_cp :], time_body])
        return with_cp.astype(np.float32)

    def _encode_diff_phases(self, bit_matrix: np.ndarray) -> np.ndarray:
        """Map ``(n_data_syms, n_carriers * bits_per_carrier)`` bits to differential multipliers."""
        n_syms = bit_matrix.shape[0]
        if self.mode == "ofdm_dbpsk":
            # bit 0 -> +1 (0 rad), bit 1 -> -1 (pi rad)
            return np.where(bit_matrix == 0, 1.0 + 0.0j, -1.0 + 0.0j)

        # Gray-coded DQPSK: (0,0)->1, (0,1)->+j, (1,1)->-1, (1,0)->-j.
        pairs = bit_matrix.reshape(n_syms, self.n_carriers, 2)
        b0 = pairs[:, :, 0]
        b1 = pairs[:, :, 1]
        mult = np.empty((n_syms, self.n_carriers), dtype=np.complex128)
        mult[(b0 == 0) & (b1 == 0)] = 1.0 + 0.0j
        mult[(b0 == 0) & (b1 == 1)] = 0.0 + 1.0j
        mult[(b0 == 1) & (b1 == 1)] = -1.0 + 0.0j
        mult[(b0 == 1) & (b1 == 0)] = 0.0 - 1.0j
        return mult

    def modulate(self, data: bytes) -> np.ndarray:
        wire_bytes = self.framer.encode(data)
        bits = bytes_to_bits(wire_bytes)
        n_data_syms = self._num_data_symbols_for_bits(bits.shape[0])
        if n_data_syms == 0:
            return self._wrap_burst(np.zeros(0, dtype=np.float32))

        padded_bits = np.zeros(n_data_syms * self.bits_per_symbol, dtype=np.uint8)
        padded_bits[: bits.shape[0]] = bits
        bit_matrix = padded_bits.reshape(n_data_syms, self.bits_per_symbol)
        diff_mult = self._encode_diff_phases(bit_matrix)

        # Prepend known reference OFDM symbol for differential phase detection.
        symbols = np.empty((1 + n_data_syms, self.sym_samples), dtype=np.float32)
        prev = _REF_BPSK.copy()
        symbols[0] = self._ofdm_modulate_symbol(prev)
        for i in range(n_data_syms):
            curr = prev * diff_mult[i]
            symbols[i + 1] = self._ofdm_modulate_symbol(curr)
            prev = curr

        return self._wrap_burst(symbols.reshape(-1))

    def _extract_carriers(
        self, rx: np.ndarray, data_start: int, n_total_syms: int
    ) -> np.ndarray | None:
        """FFT-demodulate ``n_total_syms`` OFDM symbols (including reference symbol 0)."""
        end_needed = data_start + (n_total_syms - 1) * self.sym_samples + self._rx_cp_skip + self.n_fft
        if data_start < 0 or end_needed > rx.shape[0]:
            return None

        carriers = np.empty((n_total_syms, self.n_carriers), dtype=np.complex128)
        for i in range(n_total_syms):
            start = data_start + i * self.sym_samples + self._rx_cp_skip
            seg = rx[start : start + self.n_fft]
            spec = np.fft.rfft(seg, n=self.n_fft)
            carriers[i] = spec[self.active_bins]
        return carriers

    def _decode_diff_bits(self, carriers: np.ndarray) -> np.ndarray:
        """Recover hard decision bits from differential carrier ratios."""
        diff = carriers[1:] * np.conj(carriers[:-1])
        if self.mode == "ofdm_dbpsk":
            bits = (diff.real < 0.0).astype(np.uint8)
            return bits.reshape(-1)

        # Rotate by +pi/4 so Gray-coded QPSK symbols map cleanly onto quadrant signs.
        z = diff * _ROT_PI_OVER_4
        b0 = (z.imag < 0.0).astype(np.uint8)
        b1 = (z.real < 0.0).astype(np.uint8)
        bits = np.stack([b0, b1], axis=-1)
        return bits.reshape(-1)

    def demodulate(self, audio: np.ndarray) -> tuple[bytes, dict]:
        rx = np.asarray(audio, dtype=np.float64).reshape(-1)
        sync_found, sync_offset, _peak, snr_est_db = find_chirp_sync(rx, self.chirp)
        if not sync_found:
            return b"", self._empty_info(sync_found=False, sync_offset=-1, snr_est_db=snr_est_db)

        data_start = sync_offset + self.chirp.shape[0] + self.guard_samples
        hdr_bytes_len = self.framer.hdr_wire_bytes
        hdr_data_syms = self._num_data_symbols_for_bits(hdr_bytes_len * 8)

        # Extract reference symbol + header symbols first to discover exact burst length.
        hdr_carriers = self._extract_carriers(rx, data_start, 1 + hdr_data_syms)
        if hdr_carriers is None:
            return b"", self._empty_info(
                sync_found=True, sync_offset=sync_offset, snr_est_db=snr_est_db, fec_failed=True
            )

        hdr_bits = self._decode_diff_bits(hdr_carriers)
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
        total_data_syms = self._num_data_symbols_for_bits(total_bytes_len * 8)
        all_carriers = self._extract_carriers(rx, data_start, 1 + total_data_syms)
        if all_carriers is None:
            return b"", self._empty_info(
                sync_found=True,
                sync_offset=sync_offset,
                snr_est_db=snr_est_db,
                fec_corrected=hdr_corr,
                fec_failed=True,
            )

        all_bits = self._decode_diff_bits(all_carriers)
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

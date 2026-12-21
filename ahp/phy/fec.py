"""Reed-Solomon forward error correction over GF(2^8)."""

from __future__ import annotations

_PRIM_POLY = 0x11D  # x^8 + x^4 + x^3 + x^2 + 1
_FIELD_SIZE = 256
_MAX_BLOCK_LEN = 255


def _build_gf_tables() -> tuple[list[int], list[int]]:
    """Precompute exponential and logarithm lookup tables for GF(2^8)."""
    exp = [0] * (_FIELD_SIZE * 2)
    log = [0] * _FIELD_SIZE
    x = 1
    for i in range(_MAX_BLOCK_LEN):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & _FIELD_SIZE:
            x ^= _PRIM_POLY
    for i in range(_MAX_BLOCK_LEN, _FIELD_SIZE * 2):
        exp[i] = exp[i - _MAX_BLOCK_LEN]
    return exp, log


_GF_EXP, _GF_LOG = _build_gf_tables()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("Division by zero in GF(2^8)")
    if a == 0:
        return 0
    return _GF_EXP[(_GF_LOG[a] + _MAX_BLOCK_LEN - _GF_LOG[b]) % _MAX_BLOCK_LEN]


def _gf_poly_mul(p: list[int], q: list[int]) -> list[int]:
    """Multiply polynomials represented highest-degree first."""
    res = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a == 0:
            continue
        for j, b in enumerate(q):
            if b != 0:
                res[i + j] ^= _gf_mul(a, b)
    return res


def _gf_poly_eval_desc(poly: list[int], x: int) -> int:
    """Evaluate a highest-degree-first polynomial at ``x`` via Horner's rule."""
    y = poly[0]
    for coef in poly[1:]:
        y = _gf_mul(y, x) ^ coef
    return y


def _gf_poly_eval_asc(poly: list[int], x: int) -> int:
    """Evaluate a lowest-degree-first polynomial at ``x``."""
    y = 0
    power = 1
    for coef in poly:
        if coef != 0:
            y ^= _gf_mul(coef, power)
        power = _gf_mul(power, x)
    return y


class ReedSolomonCodec:
    """Systematic Reed-Solomon codec over GF(2^8) with primitive poly ``0x11D``.

    Uses first consecutive root ``fcr = 0`` and automatically chunks payloads
    exceeding ``255 - nsym`` data bytes into independent RS blocks.
    """

    def __init__(self, nsym: int = 6) -> None:
        if nsym < 0 or nsym >= _MAX_BLOCK_LEN:
            raise ValueError(f"nsym must be in [0, 254], got {nsym}")
        self.nsym = int(nsym)
        self.max_data_len = _MAX_BLOCK_LEN - self.nsym
        self.max_errors = self.nsym // 2
        self._gen = self._build_generator(self.nsym)

    @staticmethod
    def _build_generator(nsym: int) -> list[int]:
        """Build generator polynomial prod_{i=0}^{nsym-1} (x - alpha^i)."""
        g = [1]
        for i in range(nsym):
            g = _gf_poly_mul(g, [1, _GF_EXP[i]])
        return g

    def encoded_length(self, data_len: int) -> int:
        """Return total encoded byte length for ``data_len`` payload bytes."""
        if data_len <= 0:
            return 0
        if self.nsym == 0:
            return data_len
        num_blocks = (data_len + self.max_data_len - 1) // self.max_data_len
        return data_len + num_blocks * self.nsym

    def _encode_block(self, data: bytes) -> bytes:
        if len(data) > self.max_data_len:
            raise ValueError(
                f"RS block too long: {len(data)} > {self.max_data_len}"
            )
        msg_out = bytearray(data) + bytearray(self.nsym)
        gen = self._gen
        for i in range(len(data)):
            coef = msg_out[i]
            if coef != 0:
                for j in range(1, len(gen)):
                    msg_out[i + j] ^= _gf_mul(gen[j], coef)
        # Keep original systematic data bytes followed by computed parity bytes.
        return bytes(data) + bytes(msg_out[len(data) :])

    def _syndromes(self, block: bytes) -> list[int]:
        block_list = list(block)
        return [_gf_poly_eval_desc(block_list, _GF_EXP[i]) for i in range(self.nsym)]

    def _decode_block(self, block: bytes) -> tuple[bytes, int]:
        n = len(block)
        if n <= self.nsym:
            raise ValueError(
                f"RS block length {n} must exceed nsym={self.nsym}"
            )
        if n > _MAX_BLOCK_LEN:
            raise ValueError(f"RS block length {n} exceeds {_MAX_BLOCK_LEN}")

        synd = self._syndromes(block)
        if max(synd) == 0:
            return block[: n - self.nsym], 0

        # Berlekamp-Massey algorithm (polynomials stored lowest-degree first).
        c_poly = [1]
        b_poly = [1]
        err_count = 0
        m = 1
        prev_d = 1

        for step in range(self.nsym):
            discrepancy = synd[step]
            for i in range(1, err_count + 1):
                if i < len(c_poly) and c_poly[i] != 0 and synd[step - i] != 0:
                    discrepancy ^= _gf_mul(c_poly[i], synd[step - i])

            if discrepancy == 0:
                m += 1
            else:
                old_c = c_poly.copy()
                factor = _gf_div(discrepancy, prev_d)
                needed = len(b_poly) + m
                if len(c_poly) < needed:
                    c_poly.extend([0] * (needed - len(c_poly)))
                for i, bv in enumerate(b_poly):
                    if bv != 0:
                        c_poly[i + m] ^= _gf_mul(factor, bv)

                if 2 * err_count <= step:
                    err_count = step + 1 - err_count
                    b_poly = old_c
                    prev_d = discrepancy
                    m = 1
                else:
                    m += 1

        # Trim trailing zero coefficients.
        while len(c_poly) > 1 and c_poly[-1] == 0:
            c_poly.pop()

        deg = len(c_poly) - 1
        if deg == 0 or deg > self.max_errors or deg != err_count:
            raise ValueError("Uncorrectable Reed-Solomon errors (locator degree overflow)")

        # Chien search over positions idx in [0, n - 1].
        # For r(x) = r[0]*x^(n-1) + ... + r[n-1], error locator is X_j = alpha^(n - 1 - idx).
        err_indices: list[int] = []
        err_locators: list[int] = []
        for idx in range(n):
            power = n - 1 - idx
            x_inv = _GF_EXP[(_MAX_BLOCK_LEN - power) % _MAX_BLOCK_LEN]
            if _gf_poly_eval_asc(c_poly, x_inv) == 0:
                err_indices.append(idx)
                err_locators.append(_GF_EXP[power % _MAX_BLOCK_LEN])

        if len(err_indices) != deg:
            raise ValueError("Uncorrectable Reed-Solomon errors (root count mismatch)")

        # Error evaluator polynomial Omega(x) = (S(x) * Lambda(x)) mod x^nsym (ascending).
        omega = [0] * self.nsym
        for i, si in enumerate(synd):
            if si == 0:
                continue
            for j, cj in enumerate(c_poly):
                if i + j < self.nsym and cj != 0:
                    omega[i + j] ^= _gf_mul(si, cj)

        # Formal derivative Lambda'(x) in GF(2^8): odd terms shift down by 1.
        deriv = [0] * max(1, len(c_poly) - 1)
        for i in range(1, len(c_poly), 2):
            deriv[i - 1] = c_poly[i]

        # Forney algorithm (with fcr = 0): e_j = X_j * Omega(X_j^-1) / Lambda'(X_j^-1).
        corrected = bytearray(block)
        for idx, x_loc in zip(err_indices, err_locators):
            x_inv = _gf_div(1, x_loc)
            num = _gf_mul(x_loc, _gf_poly_eval_asc(omega, x_inv))
            den = _gf_poly_eval_asc(deriv, x_inv)
            if den == 0:
                raise ValueError("Uncorrectable Reed-Solomon errors (zero Forney denominator)")
            magnitude = _gf_div(num, den)
            corrected[idx] ^= magnitude

        # Verify all syndromes are zero after correction.
        if max(self._syndromes(bytes(corrected))) != 0:
            raise ValueError("Uncorrectable Reed-Solomon errors (syndrome check failed)")

        return bytes(corrected[: n - self.nsym]), len(err_indices)

    def encode(self, data: bytes) -> bytes:
        """Encode ``data`` bytes into systematic Reed-Solomon codeword bytes."""
        if self.nsym == 0 or len(data) == 0:
            return bytes(data)
        out = bytearray()
        for offset in range(0, len(data), self.max_data_len):
            out.extend(self._encode_block(data[offset : offset + self.max_data_len]))
        return bytes(out)

    def decode(self, codeword: bytes) -> tuple[bytes, int]:
        """Decode ``codeword`` returning ``(recovered_bytes, num_corrected)``.

        Raises:
            ValueError: If any RS block contains uncorrectable errors.
        """
        if self.nsym == 0 or len(codeword) == 0:
            return bytes(codeword), 0

        out = bytearray()
        total_corrected = 0
        for offset in range(0, len(codeword), _MAX_BLOCK_LEN):
            block = codeword[offset : offset + _MAX_BLOCK_LEN]
            decoded, n_corr = self._decode_block(block)
            out.extend(decoded)
            total_corrected += n_corr
        return bytes(out), total_corrected

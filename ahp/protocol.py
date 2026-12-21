"""Finite State Machine (FSM) for the Audio Handshake Protocol (AHP)."""

from __future__ import annotations

from ahp.config import DEFAULT_ACK_TIMEOUT_MS, DEFAULT_COOLDOWN_S
from ahp.types import ProtocolState

VALID_TRANSITIONS: dict[ProtocolState, frozenset[ProtocolState]] = {
    ProtocolState.IDLE_VOICE: frozenset({
        ProtocolState.HANDSHAKE_WAIT,
    }),
    ProtocolState.HANDSHAKE_WAIT: frozenset({
        ProtocolState.KEY_EXCHANGE,
        ProtocolState.DATA_TRANSFER,
        ProtocolState.IDLE_VOICE,
    }),
    ProtocolState.KEY_EXCHANGE: frozenset({
        ProtocolState.DATA_TRANSFER,
        ProtocolState.DISCONNECT_TO_VOICE,
        ProtocolState.IDLE_VOICE,
    }),
    ProtocolState.DATA_TRANSFER: frozenset({
        ProtocolState.DATA_TRANSFER,
        ProtocolState.RESUME_REQUEST,
        ProtocolState.DISCONNECT_TO_VOICE,
    }),
    ProtocolState.RESUME_REQUEST: frozenset({
        ProtocolState.DATA_TRANSFER,
        ProtocolState.RESUME_REQUEST,
        ProtocolState.DISCONNECT_TO_VOICE,
    }),
    ProtocolState.DISCONNECT_TO_VOICE: frozenset({
        ProtocolState.IDLE_VOICE,
    }),
}


class AHPStateMachine:
    """Validated 6-state AHP protocol FSM with cooldown and timeline tracking."""

    def __init__(
        self,
        ack_timeout_ms: float = DEFAULT_ACK_TIMEOUT_MS,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
    ) -> None:
        self.ack_timeout_ms: float = float(ack_timeout_ms)
        self.cooldown_s: float = float(cooldown_s)
        self.state: ProtocolState = ProtocolState.IDLE_VOICE
        self.elapsed_ms: float = 0.0
        self.state_timeline: list[tuple[float, str]] = [
            (0.0, ProtocolState.IDLE_VOICE.value)
        ]
        self.transition_reasons: list[str] = ["init"]
        self._cooldown_until_s: float | None = None

    def in_cooldown(self, now_s: float) -> bool:
        """Return True if a post-fallback negotiation cooldown is still active."""
        if self._cooldown_until_s is None:
            return False
        return now_s < self._cooldown_until_s

    def trigger_cooldown(self, now_s: float) -> None:
        """Start a negotiation cooldown lasting ``self.cooldown_s`` from ``now_s``."""
        self._cooldown_until_s = float(now_s) + self.cooldown_s

    def record_time(self, delta_ms: float) -> float:
        """Advance the cumulative session timeline clock by ``delta_ms``."""
        if delta_ms < 0:
            raise ValueError(f"delta_ms must be non-negative, got {delta_ms}.")
        self.elapsed_ms += float(delta_ms)
        return self.elapsed_ms

    def transition(
        self,
        new_state: ProtocolState,
        time_ms: float | None = None,
        reason: str = "",
    ) -> None:
        """Transition to ``new_state`` if allowed by the AHP state table.

        Args:
            new_state: Target :class:`ProtocolState`.
            time_ms: Optional explicit cumulative timestamp in milliseconds.
            reason: Optional diagnostic label for the transition.

        Raises:
            ValueError: If the transition is not permitted from the current state.
        """
        allowed = VALID_TRANSITIONS.get(self.state, frozenset())
        if new_state not in allowed:
            raise ValueError(
                f"Invalid AHP transition: {self.state.value} -> {new_state.value}."
            )
        if time_ms is not None:
            self.elapsed_ms = float(time_ms)
        self.state = new_state
        self.state_timeline.append((self.elapsed_ms, new_state.value))
        self.transition_reasons.append(reason)

    def reset(self) -> None:
        """Reset the state machine back to ``IDLE_VOICE`` and clear history."""
        self.state = ProtocolState.IDLE_VOICE
        self.elapsed_ms = 0.0
        self.state_timeline = [(0.0, ProtocolState.IDLE_VOICE.value)]
        self.transition_reasons = ["init"]
        self._cooldown_until_s = None

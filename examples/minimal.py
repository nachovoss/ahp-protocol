"""Hand off the first flight of a synthetic booking with one lost fragment."""

from ahp.agent import run_ahp_session
from ahp.channel import TelephonyChannel, create_codec


def main():
    message = {"pnr": "X7K9Q2", "flight": "UA842", "seats": ["4A", "4B"]}
    received, metrics, _ = run_ahp_session(
        message,
        TelephonyChannel(codec=create_codec("pcm")),
        drop_frame_indices={1},  # Drop the second fragment on its first transmission.
    )
    if not metrics.confirmed or not metrics.aead_verified or received != message:
        raise RuntimeError(f"Could not verify the booking handoff ({metrics.outcome})")
    if (
        metrics.frames_total != 2
        or metrics.frames_retransmitted != 1
        or metrics.resume_requests != 1
    ):
        raise RuntimeError("Expected the receiver to request just the missing fragment")

    print(f"{received['flight']} / {received['pnr']} / seats {', '.join(received['seats'])}")
    print(
        f"{metrics.frames_total} fragments, {metrics.frames_retransmitted} retransmission, delivery confirmed"
    )


if __name__ == "__main__":
    main()

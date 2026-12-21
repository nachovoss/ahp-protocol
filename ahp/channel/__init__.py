"""Telephony channel and codec simulation subpackage."""

from ahp.channel.base import BaseCodec
from ahp.channel.codecs import AMRWBCodec, G711Codec, OpusCodec, PCMCodec, create_codec
from ahp.channel.impairments import TelephonyChannel

__all__ = [
    "BaseCodec",
    "PCMCodec",
    "G711Codec",
    "OpusCodec",
    "AMRWBCodec",
    "create_codec",
    "TelephonyChannel",
]

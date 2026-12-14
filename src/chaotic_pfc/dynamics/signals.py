"""Generators for the information-bearing messages of the communication pipeline.

Three waveforms are provided:

* :func:`binary_message`: a square-wave BPSK-style message taking values
  in ``{-1, +1}`` with a fixed bit period.
* :func:`text_message`: an ASCII text encoded as an NRZ BPSK bit stream,
  so the transmitted message looks like real digital data instead of a
  periodic square wave.
* :func:`sinusoidal_message`: a pure cosine/sine probe useful for
  spectral-response measurements.

All functions return NumPy arrays of length ``n_samples`` so they can be fed
directly to :func:`chaotic_pfc.comms.transmitter.transmit`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from chaotic_pfc._validate import require_in_range, require_positive_int
from chaotic_pfc.errors import InvalidParameterError, NonAsciiParameterError


def binary_message(n_samples: int, period: int = 20) -> NDArray[np.float64]:
    """Generate a periodic square-wave binary message.

    The output takes values in ``{+1, -1}``, with the first half of each
    period at ``+1`` and the second half at ``-1``. This is the standard
    BPSK-style message used by :func:`chaotic_pfc.comms.transmitter.transmit`.

    Parameters
    ----------
    n_samples
        Total number of samples to produce.
    period
        Length of one full ``+1`` / ``-1`` cycle. Must be a positive
        even integer; each half-cycle holds ``period // 2`` samples.

    Returns
    -------
    ndarray, shape (n_samples,)
        The message samples, each ``+1.0`` or ``-1.0``.

    Raises
    ------
    InvalidParameterError
        If ``n_samples`` is not a positive integer or ``period`` is not a
        positive even integer.

    Examples
    --------
    >>> binary_message(8, period=4)
    array([ 1.,  1., -1., -1.,  1.,  1., -1., -1.])
    """
    n_samples = require_positive_int("n_samples", n_samples, min_value=1)
    period = require_positive_int("period", period, min_value=2)
    if period % 2 != 0:
        raise InvalidParameterError(f"period must be a positive even integer, got {period}")
    half = period // 2
    block = np.concatenate([np.ones(half), -np.ones(half)])
    num_blocks = int(np.ceil(n_samples / period))
    return np.tile(block, num_blocks)[:n_samples]


def text_message(text: str, n_samples: int, *, bit_period: int = 20) -> NDArray[np.float64]:
    """Encode *text* as an NRZ BPSK message of length *n_samples*.

    Each character is converted to its 8-bit ASCII representation, the
    resulting bit stream is mapped to ``{+1, -1}`` (bit ``1`` → ``+1``,
    bit ``0`` → ``-1``) and every bit is held for *bit_period* samples
    (non-return-to-zero). The encoded block is tiled to fill exactly
    ``n_samples`` samples, mirroring :func:`binary_message`.

    Unlike :func:`binary_message` (a periodic square wave), this produces
    an irregular run-length pattern that resembles a real digital
    transmission, which is what the ``comm-*`` figures use as their
    information-bearing message.

    Parameters
    ----------
    text
        Message text. Must contain only ASCII characters so it can be
        encoded to a single byte per character.
    n_samples
        Total number of samples to produce.
    bit_period
        Number of samples each bit is held. Must be a positive integer.

    Returns
    -------
    ndarray, shape (n_samples,)
        The BPSK message samples, each ``+1.0`` or ``-1.0``.

    Raises
    ------
    InvalidParameterError
        If ``n_samples`` or ``bit_period`` is not a positive integer, or ``text``
        is empty or not a string.
    UnicodeEncodeError
        If ``text`` contains characters outside the ASCII range.

    Examples
    --------
    ``"A"`` encodes to ``0b01000001``; with one sample per bit this is

    >>> text_message("A", 8, bit_period=1)
    array([-1.,  1., -1., -1., -1., -1., -1.,  1.])
    """
    n_samples = require_positive_int("n_samples", n_samples, min_value=1)
    bit_period = require_positive_int("bit_period", bit_period, min_value=1)
    if not isinstance(text, str) or not text:
        raise InvalidParameterError("text must be a non-empty string")

    try:
        encoded = text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise NonAsciiParameterError(
            exc.encoding, exc.object, exc.start, exc.end, exc.reason
        ) from exc
    byte_values = np.frombuffer(encoded, dtype=np.uint8)
    bits = np.unpackbits(byte_values)
    symbols = np.where(bits == 1, 1.0, -1.0)
    block = np.repeat(symbols, bit_period)
    num_blocks = int(np.ceil(n_samples / len(block)))
    return np.tile(block, num_blocks)[:n_samples]


def sinusoidal_message(n_samples: int, normalised_freq: float = 0.1) -> NDArray[np.float64]:
    """Generate a single-tone sinusoidal probe signal.

    Useful for frequency-response characterisation: feeding the output of
    this function through the transmitter/channel/receiver chain shows
    the system's gain and phase at one specific frequency.

    Parameters
    ----------
    n_samples
        Number of samples to produce.
    normalised_freq
        Frequency in cycles per sample. Must satisfy ``0 < f < 0.5`` to
        avoid aliasing (Nyquist at ``f = 0.5``). The default of ``0.1``
        gives ten samples per cycle.

    Returns
    -------
    ndarray, shape (n_samples,)
        The samples ``sin(2π · normalised_freq · n)`` for
        ``n = 0, 1, …, n_samples − 1``.

    Raises
    ------
    InvalidParameterError
        If ``n_samples`` is not a positive integer or *normalised_freq* is not
        strictly between 0 and 0.5.
    """
    n_samples = require_positive_int("n_samples", n_samples, min_value=1)
    normalised_freq = require_in_range(
        "normalised_freq", normalised_freq, 0.0, 0.5, closed="neither"
    )
    n = np.arange(n_samples)
    return np.sin(2.0 * np.pi * normalised_freq * n)

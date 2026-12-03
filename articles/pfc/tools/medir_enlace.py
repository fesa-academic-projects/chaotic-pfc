#!/usr/bin/env python3
"""Measure BER and synchronisation of the filtered chaotic link.

The experiment keeps the link filter fixed (9-tap Hamming low-pass,
``omega_c/pi = 0.52``) and varies two things:

* the cutoff of the 201-tap Hamming channel, from ``0.99`` down to ``0.45``;
* the fixed-point resolution of the link filter: ``float64``, 16, 12 and
  8 bits.

The message is a fixed pseudorandom antipodal NRZ sequence of 50,000 bits
(seed 42), held for 20 samples per bit.  The channel has no noise, so the
BER measures only the bandwidth limitation and the coefficient
quantisation.  The synchronisation error is
``|x3(n - 100) - x3_hat(n)|`` from ``n0 = 200``; the link is considered
synchronised when it stays below ``1e-3``.

Outputs ``ber.json`` and ``ber.csv`` under ``data/analysis_output/enlace``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import firwin

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from chaotic_pfc.comms.channel import fir_channel  # noqa: E402
from chaotic_pfc.comms.metrics import comm_metrics  # noqa: E402
from chaotic_pfc.comms.receiver import receive, receive_order_n  # noqa: E402
from chaotic_pfc.comms.transmitter import transmit, transmit_order_n  # noqa: E402

SEED_BITS = 42
SEED_STATE = 42
N_BITS = 50_000
BIT_PERIOD = 20
N_SAMPLES = N_BITS * BIT_PERIOD + 300
TRANSIENT = 200
DELAY = 100
MU = 0.01
ALPHA = 1.4
BETA = 0.3
FILTER_TAPS = 9
FILTER_CUTOFF = 0.52
CHANNEL_TAPS = 201
EPS_SYNC = 1e-3
CUTOFFS = (0.99, 0.90, 0.80, 0.70, 0.60, 0.55, 0.50, 0.45)
QUANT_BITS = (None, 16, 12, 8)
OUT = ROOT / "data" / "analysis_output" / "enlace"


def quantize(coeffs: np.ndarray, bits: int | None) -> np.ndarray:
    """Quantise *coeffs* to a signed fixed-point format with *bits* bits."""
    if bits is None:
        return coeffs.copy()
    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))
    scale = qmax / float(np.max(np.abs(coeffs)))
    q = np.clip(np.round(scale * coeffs), qmin, qmax).astype(np.int64)
    return np.asarray(q / scale, dtype=np.float64)


def message() -> np.ndarray:
    """Return the fixed 50,000-bit antipodal NRZ message, padded to N_SAMPLES."""
    rng = np.random.default_rng(SEED_BITS)
    bits = rng.integers(0, 2, N_BITS)
    m = np.repeat(2 * bits - 1, BIT_PERIOD).astype(np.float64)
    return np.pad(m, (0, N_SAMPLES - m.size), mode="edge")


def run_scenario(
    m: np.ndarray,
    coeffs: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    cutoff: float,
    bits: int | None,
) -> dict[str, Any]:
    """Run one (cutoff, quantisation) scenario."""
    c = quantize(coeffs, bits)
    started = time.perf_counter()
    s, state_tx = transmit_order_n(m, c, mu=MU, alpha=ALPHA, beta=BETA, x0=x0)
    r, _ = fir_channel(s, cutoff=cutoff, num_taps=CHANNEL_TAPS)
    m_hat, state_rx = receive_order_n(r, c, mu=MU, alpha=ALPHA, beta=BETA, y0=y0)
    metrics = comm_metrics(m, m_hat, transient=TRANSIENT, bit_period=BIT_PERIOD, delay=DELAY)
    e = np.abs(
        state_tx[2, TRANSIENT - DELAY : N_SAMPLES - DELAY] - state_rx[2, TRANSIENT:N_SAMPLES]
    )
    elapsed = time.perf_counter() - started
    return {
        "cutoff": cutoff,
        "bits": bits,
        "ber": float(metrics["ber"]),
        "errors": round(metrics["ber"] * (metrics["n_samples"] // BIT_PERIOD)),
        "n_bits": int(metrics["n_samples"] // BIT_PERIOD),
        "sync_ok": bool(np.all(e < EPS_SYNC)),
        "sync_max": float(np.max(e)),
        "gain": float(np.sum(c)),
        "elapsed_s": round(elapsed, 3),
    }


def run_no_filter(m: np.ndarray, cutoff: float) -> dict[str, Any]:
    """Run the no-filter link at one channel cutoff."""
    started = time.perf_counter()
    s = transmit(m, mu=MU, alpha=ALPHA, beta=BETA, x0=0.0, y0=0.0)
    r, _ = fir_channel(s, cutoff=cutoff, num_taps=CHANNEL_TAPS)
    rng = np.random.default_rng(SEED_STATE)
    y0 = float(rng.random())
    z0 = float(rng.random())
    m_hat = receive(r, mu=MU, alpha=ALPHA, beta=BETA, y0=y0, z0=z0)
    metrics = comm_metrics(m, m_hat, transient=TRANSIENT, bit_period=BIT_PERIOD, delay=DELAY)
    x1 = s - MU * m
    y1 = r - MU * m_hat
    e = np.abs(x1[TRANSIENT - DELAY : N_SAMPLES - DELAY] - y1[TRANSIENT:N_SAMPLES])
    elapsed = time.perf_counter() - started
    return {
        "cutoff": cutoff,
        "ber": float(metrics["ber"]),
        "errors": round(metrics["ber"] * (metrics["n_samples"] // BIT_PERIOD)),
        "n_bits": int(metrics["n_samples"] // BIT_PERIOD),
        "sync_ok": bool(np.all(e < EPS_SYNC)),
        "sync_max": float(np.max(e)),
        "elapsed_s": round(elapsed, 3),
    }


def main() -> int:
    """Run every scenario and write the JSON/CSV tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-filter-only",
        action="store_true",
        help="Keep the filtered results and run only the eight no-filter scenarios.",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    m = message()
    rng_state = np.random.default_rng(SEED_STATE)
    x0 = 0.5 * rng_state.random(FILTER_TAPS)
    y0 = 0.5 * rng_state.random(FILTER_TAPS)
    coeffs = firwin(
        FILTER_TAPS,
        FILTER_CUTOFF,
        window="hamming",
        pass_zero=True,
        fs=2.0,
    )
    if args.no_filter_only:
        payload = json.loads((OUT / "ber.json").read_text(encoding="utf-8"))
        payload["no_filter"] = [run_no_filter(m, cutoff) for cutoff in CUTOFFS]
        (OUT / "ber.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with (OUT / "no_filter.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(payload["no_filter"][0]))
            writer.writeheader()
            writer.writerows(payload["no_filter"])
        for result in payload["no_filter"]:
            print(
                f"cutoff={result['cutoff']:.2f}  no filter  "
                f"BER={result['ber']:.3e}  errors={result['errors']:>5}  "
                f"sync={'yes' if result['sync_ok'] else 'no ':>3}  {result['elapsed_s']:.1f}s"
            )
        print(f"updated {OUT / 'ber.json'}")
        print(f"wrote {OUT / 'no_filter.csv'}")
        return 0

    results: list[dict[str, Any]] = []
    for cutoff in CUTOFFS:
        for bits in QUANT_BITS:
            result = run_scenario(m, coeffs, x0, y0, cutoff, bits)
            results.append(result)
            label = "float64" if bits is None else f"{bits} bits"
            print(
                f"cutoff={cutoff:.2f}  {label:<8}  "
                f"BER={result['ber']:.3e}  errors={result['errors']:>3}  "
                f"sync={'yes' if result['sync_ok'] else 'no ':>3}  "
                f"max={result['sync_max']:.3e}  {result['elapsed_s']:.1f}s",
                flush=True,
            )
    no_filter = [run_no_filter(m, cutoff) for cutoff in CUTOFFS]
    payload = {
        "description": (
            "Filtered chaotic link over a noiseless band-limited channel: BER "
            "and synchronisation versus channel cutoff and fixed-point "
            "resolution of the link filter."
        ),
        "seed_bits": SEED_BITS,
        "seed_state": SEED_STATE,
        "n_bits": N_BITS,
        "bit_period": BIT_PERIOD,
        "n_samples": N_SAMPLES,
        "transient": TRANSIENT,
        "delay": DELAY,
        "mu": MU,
        "alpha": ALPHA,
        "beta": BETA,
        "filter_taps": FILTER_TAPS,
        "filter_cutoff": FILTER_CUTOFF,
        "channel_taps": CHANNEL_TAPS,
        "eps_sync": EPS_SYNC,
        "cutoffs": list(CUTOFFS),
        "quant_bits": list(QUANT_BITS),
        "results": results,
        "no_filter": no_filter,
    }
    (OUT / "ber.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (OUT / "ber.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (OUT / "no_filter.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(no_filter[0]))
        writer.writeheader()
        writer.writerows(no_filter)
    total = sum(result["elapsed_s"] for result in results)
    print(f"wrote {OUT / 'ber.json'}")
    print(f"wrote {OUT / 'ber.csv'}")
    print(f"total scenario time: {total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

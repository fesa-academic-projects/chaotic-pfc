"""Regression values for the global-β seed labels of Section IV-E."""

from __future__ import annotations

from chaotic_pfc.paper.numbers import (
    GLOBAL_KAISER_BETAS,
    SEED_LIST,
    seed_statistics,
)

# Nc per configuration and seed, measured with the protocol D of
# ``paper.numbers.seed_runs`` on the versioned sweeps.
NC = {
    15.0: {
        "lowpass": [638, 637, 637, 635, 636, 636, 638, 640, 637, 636],
        "highpass": [97, 102, 101, 101, 105, 101, 104, 100, 101, 101],
        "bandpass": [308, 310, 311, 306, 305, 305, 309, 305, 308, 305],
        "bandstop": [43, 42, 43, 43, 44, 42, 40, 40, 44, 42],
    },
    15.5: {
        "lowpass": [634, 630, 631, 633, 638, 632, 634, 633, 631, 631],
        "highpass": [101, 99, 103, 101, 101, 102, 101, 102, 104, 102],
        "bandpass": [310, 308, 308, 309, 308, 310, 310, 308, 309, 310],
        "bandstop": [42, 39, 40, 41, 40, 41, 41, 41, 41, 40],
    },
    16.0: {
        "lowpass": [647, 647, 647, 647, 640, 639, 642, 647, 646, 648],
        "highpass": [96, 96, 98, 96, 96, 95, 98, 96, 97, 96],
        "bandpass": [310, 308, 311, 311, 306, 311, 314, 311, 303, 305],
        "bandstop": [43, 41, 38, 40, 42, 39, 38, 40, 41, 40],
    },
    16.5: {
        "lowpass": [649, 649, 645, 646, 652, 647, 648, 651, 644, 645],
        "highpass": [87, 88, 88, 87, 88, 86, 88, 86, 89, 91],
        "bandpass": [304, 309, 309, 310, 307, 308, 304, 305, 308, 306],
        "bandstop": [37, 41, 39, 42, 39, 38, 40, 40, 37, 38],
    },
}

# Extra per-filter plateau values that are not part of the global comparison.
NC_FILTER = {
    0.5: {
        "bandstop": [108, 105, 105, 109, 107, 105, 106, 109, 105, 108],
    },
    1.0: {
        "bandstop": [78, 83, 80, 80, 82, 82, 86, 79, 79, 79],
    },
    1.5: {
        "bandstop": [62, 63, 61, 63, 61, 61, 66, 61, 62, 63],
    },
    2.0: {
        "bandstop": [48, 50, 49, 46, 47, 46, 49, 51, 48, 50],
    },
    17.0: {
        "lowpass": [649, 655, 648, 650, 647, 651, 653, 651, 653, 654],
    },
    17.5: {
        "lowpass": [636, 636, 634, 638, 634, 638, 635, 633, 636, 640],
    },
}


def _seeds() -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for beta, filters in {**NC, **NC_FILTER}.items():
        for filter_type, values in filters.items():
            out[f"{filter_type}.kaiser.{beta:g}"] = {
                "ft": filter_type,
                "role": "global_beta",
                "label": f"Kaiser (beta_K={beta:g})",
                "ncs": dict(zip(SEED_LIST, values, strict=True)),
                "kaiser": True,
                "beta": beta,
                "sha256": "0" * 64,
            }
    out["bandstop.boxcar"] = {
        "ft": "bandstop",
        "role": "best_fixed",
        "label": "Rectangular",
        "ncs": dict(
            zip(SEED_LIST, [117, 112, 115, 117, 117, 116, 114, 117, 117, 118], strict=True)
        ),
        "kaiser": False,
        "beta": None,
        "sha256": "0" * 64,
    }
    return out


def test_global_labels_reproduce_the_seed_table() -> None:
    labels = seed_statistics(_seeds())

    assert labels["SEED.global.15.0.mean_cells"] == "1087.80"
    assert labels["SEED.global.15.0.std_cells"] == "3.26"
    assert labels["SEED.global.15.0.mean_pct"] == "9.0650"
    assert labels["SEED.global.15.0.std_pct"] == "0.0272"
    assert labels["SEED.global.15.5.mean_cells"] == "1083.90"
    assert labels["SEED.global.15.5.mean_pct"] == "9.0325"
    assert labels["SEED.global.16.0.mean_cells"] == "1090.60"
    assert labels["SEED.global.16.0.std_cells"] == "4.35"
    assert labels["SEED.global.16.0.mean_pct"] == "9.0883"
    assert labels["SEED.global.16.0.std_pct"] == "0.0363"
    assert labels["SEED.global.16.5.mean_cells"] == "1081.50"
    assert labels["SEED.global.16.5.mean_pct"] == "9.0125"


def test_per_filter_labels_at_beta_16() -> None:
    labels = seed_statistics(_seeds())

    assert labels["SEED.lowpass.16.0.mean"] == "645.00"
    assert labels["SEED.lowpass.16.0.std"] == "3.33"
    assert labels["SEED.highpass.16.0.mean"] == "96.40"
    assert labels["SEED.highpass.16.0.std"] == "0.97"
    assert labels["SEED.bandpass.16.0.mean"] == "309.00"
    assert labels["SEED.bandpass.16.0.std"] == "3.40"
    assert labels["SEED.bandstop.16.0.mean"] == "40.20"
    assert labels["SEED.bandstop.16.0.std"] == "1.62"


def test_beta_16_is_the_seed_mean_maximum() -> None:
    labels = seed_statistics(_seeds())
    means = {
        beta: float(labels[f"SEED.global.{beta:.1f}.mean_cells"]) for beta in GLOBAL_KAISER_BETAS
    }

    assert max(means, key=means.__getitem__) == 16.0
    assert means[16.0] > means[15.0] > means[15.5] > means[16.5]


def test_filter_plateau_labels_and_previous_jcis_values() -> None:
    labels = seed_statistics(_seeds())

    assert labels["SEED.lowpass.17.0.mean"] == "651.10"
    assert labels["SEED.lowpass.17.0.std"] == "2.64"
    assert labels["SEED.lowpass.17.5.mean"] == "636.00"
    assert labels["SEED.lowpass.17.5.std"] == "2.16"

    assert labels["SEED.bandstop.0.5.mean"] == "106.70"
    assert labels["SEED.bandstop.0.5.std"] == "1.70"
    assert labels["SEED.bandstop.1.0.mean"] == "80.80"
    assert labels["SEED.bandstop.1.0.std"] == "2.44"
    assert labels["SEED.bandstop.1.5.mean"] == "62.30"
    assert labels["SEED.bandstop.1.5.std"] == "1.57"
    assert labels["SEED.bandstop.2.0.mean"] == "48.40"
    assert labels["SEED.bandstop.2.0.std"] == "1.71"

    # The per-filter values used by the JCIS seed check remain available.
    assert labels["SEED.lowpass.17.0.mean"] == "651.10"
    assert labels["SEED.highpass.15.5.mean"] == "101.60"
    assert labels["SEED.bandpass.15.5.mean"] == "309.00"
    assert labels["SEED.bandstop.0.5.mean"] == "106.70"
    assert labels["SEED.bandstop.rectangular.mean"] == "116.00"
    assert labels["SEED.bandstop.rectangular.std"] == "1.83"

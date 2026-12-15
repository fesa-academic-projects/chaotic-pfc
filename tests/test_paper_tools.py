"""Coverage for the manuscript tooling.

Exercise the bulk of ``chaotic_pfc.paper.numbers`` (``compute`` and every
section), the ``paper.figures`` generators and the ``run paper-figures`` CLI on
a synthetic tree that mirrors the canonical layout of the versioned sweeps (six
fixed windows plus 25 Kaiser betas per filter type). The grids are reduced so
the tests stay in the fast suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import chaotic_pfc.paper.figures as paper_figures
from chaotic_pfc.cli import main
from chaotic_pfc.paper.numbers import compute, load_all, sensitivity_report
from tests._paper_synthetic import build_synthetic_sweeps

# The synthetic tree renders figures and runs the full ``compute`` pass, so the
# module is kept out of the fast suite (``make test-fast``); the CI coverage run
# executes the whole suite and therefore still measures these modules.
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def sweeps_tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_synthetic_sweeps(tmp_path_factory.mktemp("synthetic-sweeps"))


# ── paper numbers ───────────────────────────────────────────────────────────


def test_compute_covers_every_section(sweeps_tree: Path) -> None:
    out = compute(sweeps_tree, extras=False)
    # One label group per section: recalculation, tables, Spearman, totals,
    # maps, density, concordance, Kaiser, robustness, cost and DC gain.
    for key in (
        "RECALC.n_fallback",
        "T2.lowpass.1.Nc",
        "SP.lowpass",
        "TOT.chaotic",
        "MAP.lowpass.max_wc_by_Nz",
        "MAP_PER_FILTER.lowpass.max_wc_by_Nz",
        "DEN.max_global",
        "DEN_FULL.max_global",
        "CON.lowpass.pooled_Nz_le10",
        "KAI.lowpass.all",
        "ROB.all.pct_mean_above_2se",
        "COST.sum_n_iters_used",
        "GAIN.n_absG_lt_0.1",
        "GAIN.highpass.Nz_x_wc",
        "TOT28.lowpass.pct_divergent",
        "POS28.positive",
        "KAI.global.pct_chaotic",
    ):
        assert key in out, f"missing label {key}"
    # 544 core labels for the synthetic 172-configuration layout: the original
    # 524, plus 9 per-filter map labels and 11 full-density labels used by the
    # PFC. ``COST.regen_wall_seconds`` is added when the local regeneration
    # cache (``.cache/paper/regen_seconds.txt``) is present.
    assert len(set(out) - {"COST.regen_wall_seconds"}) == 544
    assert len(out) in (544, 545)
    assert len(load_all(sweeps_tree)) == 172


def test_compute_cli_writes_json(sweeps_tree: Path, tmp_path: Path) -> None:
    target = tmp_path / "numbers.json"
    assert main(["paper", "numbers", "--sweep-dir", str(sweeps_tree), "--json", str(target)]) == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["TOT.chaotic"] == compute(sweeps_tree, extras=False)["TOT.chaotic"]


def test_load_all_rejects_corrupt_checkpoint(tmp_path: Path) -> None:
    bad = tmp_path / "variables_lyapunov.npz"
    bad.write_bytes(b"not an npz")
    with pytest.raises(ValueError, match="invalid or corrupted checkpoint"):
        load_all(tmp_path)


def test_paper_numbers_missing_sweeps_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "paper",
            "numbers",
            "--sweep-dir",
            str(tmp_path / "empty"),
            "--json",
            str(tmp_path / "out.json"),
        ]
    )
    assert rc == 1
    assert capsys.readouterr().err.startswith("error:")


def test_sensitivity_report(sweeps_tree: Path) -> None:
    report = sensitivity_report(load_all(sweeps_tree))
    assert "Table III order (28 rows)" in report
    assert report.count("\n") > 30


# ── paper figures ───────────────────────────────────────────────────────────


def test_fig_kaiser_beta(
    sweeps_tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paper_figures, "DATA_DIR", sweeps_tree)
    paper_figures.fig_kaiser_beta(tmp_path)
    assert (tmp_path / "fig_kaiser_beta.svg").is_file()


def test_fig_chaotic_density_norm(
    sweeps_tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paper_figures, "DATA_DIR", sweeps_tree)
    paper_figures.fig_chaotic_density_norm(tmp_path)
    assert (tmp_path / "fig_chaotic_density_norm.svg").is_file()


# ── run paper-figures (camera-ready panels) ─────────────────────────────────


def test_run_paper_figures_cli(sweeps_tree: Path, tmp_path: Path) -> None:
    rc = main(
        [
            "run",
            "paper-figures",
            "--sweep-dir",
            str(sweeps_tree),
            "--output-dir",
            str(tmp_path),
            "--only",
            "all",
            "--formats",
            "svg",
        ]
    )
    assert rc == 0
    assert (tmp_path / "simac" / "simac_fig1a_hamming_highpass.svg").is_file()
    assert (tmp_path / "simac" / "simac_fig1_legenda.svg").is_file()
    assert (tmp_path / "jcis" / "kaiser_b2p0_lowpass_classification_interleaved.svg").is_file()
    assert (tmp_path / "jcis" / "fig_chaotic_density.svg").is_file()


def test_seed_cache_key_invalidates_when_npz_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing the canonical .npz must force a fresh seed run."""
    import numpy as np

    from chaotic_pfc import sweep as sweep_pkg
    from chaotic_pfc.paper import numbers as paper_numbers
    from chaotic_pfc.sweep import SweepResult, load_sweep, save_sweep

    tree = tmp_path / "sweeps"
    metadata = {
        "n_discard": 1,
        "n_map": 2,
        "n_initial": 1,
        "kaiser_beta": 5.0,
        "bandwidth": 0.05,
        "alpha": 1.4,
        "beta": 0.3,
        "adaptive": False,
        "n_map_min": 1,
        "tol": 1e-3,
    }
    recs: list[SweepResult] = []
    for ft in paper_numbers.TYPES:
        for window, name, _ in paper_numbers.FIXED:
            result = SweepResult(
                lambda_max=np.array([[0.01, 0.02]]),
                lambda_std=np.zeros((1, 2)),
                num_taps_grid=np.array([3]),
                cutoff_grid=np.array([0.25, 0.5]),
                window=window,
                filter_type=ft,
                n_iters_used=np.array([[2.0, 2.0]]),
                v_mean=np.array([[0.01, 0.02]]),
                metadata=dict(metadata),
            )
            path = tree / f"{name} ({ft})" / "variables_lyapunov.npz"
            save_sweep(result, path)
            recs.append(load_sweep(path))
        result = SweepResult(
            lambda_max=np.array([[0.01, 0.02]]),
            lambda_std=np.zeros((1, 2)),
            num_taps_grid=np.array([3]),
            cutoff_grid=np.array([0.25, 0.5]),
            window="kaiser",
            filter_type=ft,
            n_iters_used=np.array([[2.0, 2.0]]),
            v_mean=np.array([[0.01, 0.02]]),
            metadata=dict(metadata),
        )
        path = tree / "kaiser" / ft / "beta_5.00" / "variables_lyapunov.npz"
        save_sweep(result, path)
        recs.append(load_sweep(path))

    calls: list[int] = []

    def fake_run_sweep(**kwargs: object) -> SweepResult:
        calls.append(int(kwargs["seed"]))
        return SweepResult(
            lambda_max=np.array([[0.01]]),
            lambda_std=np.zeros((1, 1)),
            num_taps_grid=np.array([3]),
            cutoff_grid=np.array([0.25]),
            window=str(kwargs["window"]),
            filter_type=str(kwargs["filter_type"]),
            metadata={},
        )

    monkeypatch.setattr(sweep_pkg, "run_sweep", fake_run_sweep)
    monkeypatch.setattr(paper_numbers, "CACHE", tmp_path / "cache")

    paper_numbers.seed_runs(tree, recs)
    cache = tmp_path / "cache" / "seeds"
    n_configs = len(paper_numbers.TYPES) * 2 + 1
    assert len(calls) == n_configs * len(paper_numbers.SEED_LIST)
    first_cache = {p.name for p in cache.glob("*.json")}
    assert len(first_cache) == len(calls)

    changed = tree / "Rectangular (lowpass)" / "variables_lyapunov.npz"
    result = load_sweep(changed)
    result.lambda_max[0, 0] = 0.02
    save_sweep(result, changed)

    calls.clear()
    paper_numbers.seed_runs(tree, recs)
    assert len(calls) == len(paper_numbers.SEED_LIST)
    assert {p.name for p in cache.glob("*.json")} > first_cache

    lowpass = sorted(cache.glob("*.json"))
    payloads = [json.loads(p.read_text()) for p in lowpass if p.name.startswith("lowpass.boxcar")]
    assert payloads
    assert all(len(str(p["sha256"])) == 64 for p in payloads)


def test_concordance_excludes_non_finite_filter_coefficients(sweeps_tree: Path) -> None:
    """[30] Hann and Bartlett with two taps cannot enter the six-window vote."""
    import numpy as np

    from chaotic_pfc.paper.numbers import FIXED, fixed_of, section_concordance
    from chaotic_pfc.stats._common import pct
    from chaotic_pfc.sweep import precompute_fir_bank

    recs = load_all(sweeps_tree)
    out: dict[str, object] = {}
    section_concordance(recs, out)
    for ft in ("lowpass", "highpass", "bandpass", "bandstop"):
        fx = fixed_of(recs, ft)
        orders = np.asarray(fx["boxcar"].num_taps_grid, dtype=np.int64)
        cutoffs = np.asarray(fx["boxcar"].cutoff_grid, dtype=np.float64)
        arrays = [np.asarray(fx[w].lambda_max, dtype=np.float64) for w, _, _ in FIXED]
        classes = np.stack([np.where(np.isnan(a), -1, np.where(a > 5e-3, 1, 0)) for a in arrays])
        agree = np.all(classes == classes[0], axis=0)
        valid = np.ones_like(agree, dtype=bool)
        for window, _, _ in FIXED:
            bank, _ = precompute_fir_bank(orders, cutoffs, ft, window)
            valid &= np.isfinite(bank).all(axis=2)
        if ft in ("lowpass", "bandpass"):
            assert not valid[0].any(), "the two-tap Hann/Bartlett row must be excluded"
        nz = orders - 1
        le10 = (nz <= 10)[:, None] & valid
        gt20 = (nz > 20)[:, None] & valid
        assert out[f"CON.{ft}.pooled_Nz_le10"] == pct(int(agree[le10].sum()), int(le10.sum()), 1)
        assert out[f"CON.{ft}.pooled_Nz_gt20"] == pct(int(agree[gt20].sum()), int(gt20.sum()), 1)

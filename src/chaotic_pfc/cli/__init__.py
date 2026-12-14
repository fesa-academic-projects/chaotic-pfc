"""Unified command-line interface for the chaotic_pfc package.

The parser layout is ``chaotic-pfc run <experiment> [options]``, where
``<experiment>`` is one of the pipeline stages (``attractors``,
``sensitivity``, ``comm-ideal``, ``comm-fir``, ``comm-order-n``,
``lyapunov``, ``sweep {compute,plot,beta-sweep,plot-3d}``,
``analysis [export-tables|plot-chaotic-map|plot-chaotic-density]``,
``paper-figures``, ``all``).

Each experiment lives in its own submodule and exposes two functions:

* ``add_parser(subparsers)``: register the experiment's own parser and
  flags onto the given ``argparse._SubParsersAction[Any]``.
* ``run(args)``: execute the experiment using the parsed namespace.

The sub-commands under ``sweep`` (``compute`` and ``plot``) use the
same pattern recursively, producing a two-level parser tree
(``run → sweep → {compute, plot}``).

Adding a new experiment is a matter of dropping a new submodule here
and appending its name to ``EXPERIMENTS`` below.
"""

from __future__ import annotations

import argparse
import sys

from .._version import __version__
from . import (
    analysis,
    attractors,
    checkpoints,
    comm_fir,
    comm_ideal,
    comm_order_n,
    lyapunov,
    paper,
    paper_figures,
    run_all,
    sensitivity,
    sweep,
)
from ._common import guard

# Ordered iterable: the help text renders subcommands in this order.
EXPERIMENTS = (
    attractors,
    sensitivity,
    comm_ideal,
    comm_fir,
    comm_order_n,
    lyapunov,
    sweep,
    analysis,
    paper_figures,
    run_all,
)

# Top-level groups rendered after ``run`` (e.g. ``chaotic-pfc paper …``).
GROUPS = (paper, checkpoints)


def build_parser() -> argparse.ArgumentParser:
    """Assemble the top-level parser with every experiment registered.

    Returns
    -------
    argparse.ArgumentParser
        A parser whose namespace carries a ``_run`` attribute pointing
        at the callable to invoke for the selected subcommand.
    """
    parser = argparse.ArgumentParser(
        prog="chaotic-pfc",
        description="Chaotic communication system based on the Hénon map.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show the full traceback on error (or set $CHAOTIC_PFC_DEBUG=1).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress informational output (errors are still printed).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print extra progress information.",
    )
    parser.add_argument(
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="Colourise terminal messages (auto honours $NO_COLOR; default: auto).",
    )
    parser.add_argument(
        "--no-progress",
        dest="no_progress",
        action="store_true",
        help="Disable the progress counter on long operations.",
    )

    # Top-level groups: only "run" for now, but keeping the tree open
    # for future additions (e.g. "chaotic-pfc info", "chaotic-pfc ls").
    top_subparsers = parser.add_subparsers(
        dest="group",
        title="groups",
        metavar="<group>",
    )

    # ── `chaotic-pfc run <experiment>` ────────────────────────────────────
    run_parser = top_subparsers.add_parser(
        "run",
        help="Run an experiment or the full pipeline.",
        description="Run a single experiment or the full pipeline.",
    )
    run_subparsers = run_parser.add_subparsers(
        dest="experiment",
        title="experiments",
        metavar="<experiment>",
        required=True,
    )
    for module in EXPERIMENTS:
        module.add_parser(run_subparsers)

    # ── top-level groups (``paper``, ...) ─────────────────────────────────
    for module in GROUPS:
        module.add_parser(top_subparsers)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` (or :data:`sys.argv`) and dispatch to the right experiment.

    Parameters
    ----------
    argv
        Optional list of arguments. Defaults to ``sys.argv[1:]``.
        Passing an explicit ``argv`` is what makes ``tests.test_cli``
        possible without shelling out to a subprocess.

    Returns
    -------
    int
        Exit code. ``0`` on success, ``2`` when the user requested help
        without picking a subcommand (argparse convention).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    runner = getattr(args, "_run", None)
    if not runner:
        parser.print_help()
        return 2

    # Expected failures become a one-line message on stderr and exit code 1
    # (usage errors stay with argparse, i.e. 2); ``--debug`` re-raises.
    return guard(runner)(args) or 0


if __name__ == "__main__":
    sys.exit(main())

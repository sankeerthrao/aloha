"""
Command-line interface for the ALOHA robot teleoperation system.

Provides the ``aloha`` entry-point with subcommands for system information,
configuration management, dataset operations, health diagnostics, and more.

Usage::

    aloha info
    aloha config show
    aloha config init --output ./aloha_config.yaml
    aloha dataset info /path/to/dataset
    aloha dataset validate /path/to/dataset
    aloha dataset compress /src /dst --compression gzip --level 4
    aloha health
    aloha version
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import click

from aloha_scripts import __version__


# ---------------------------------------------------------------------------
# Config file discovery (mirrors core.config._DEFAULT_CONFIG_PATHS)
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG_PATHS = [
    Path("aloha_config.yaml"),
    Path.home() / ".config" / "aloha" / "config.yaml",
    Path("/etc/aloha/config.yaml"),
]


def _find_config_path() -> str:
    """Return the path of the first config file found, or '(none found)'."""
    env_path = os.environ.get("ALOHA_CONFIG")
    if env_path:
        return env_path
    for candidate in _DEFAULT_CONFIG_PATHS:
        if candidate.is_file():
            return str(candidate)
    return "(none found)"


# ---------------------------------------------------------------------------
# Top-level group
# ---------------------------------------------------------------------------

@click.group()
def main() -> None:
    """ALOHA: A Low-cost Open-source Hardware System for Bimanual Teleoperation."""


# ---------------------------------------------------------------------------
# aloha info
# ---------------------------------------------------------------------------

@main.command()
def info() -> None:
    """Display system information about the ALOHA installation."""
    import numpy as np

    from aloha_scripts.core.config import load_config

    config = load_config()

    click.echo(f"ALOHA version:    {__version__}")
    click.echo(f"Config file:      {_find_config_path()}")
    click.echo(f"Python version:   {sys.version.split()[0]}")
    click.echo(f"NumPy version:    {np.__version__}")
    click.echo(f"Data directory:   {config.data_dir or '(not set)'}")


# ---------------------------------------------------------------------------
# aloha config (group)
# ---------------------------------------------------------------------------

@main.group()
def config() -> None:
    """Manage ALOHA configuration."""


@config.command("show")
def config_show() -> None:
    """Show the current configuration as YAML."""
    import yaml

    from aloha_scripts.core.config import load_config

    cfg = load_config()
    click.echo(yaml.dump(cfg.to_dict(), default_flow_style=False, sort_keys=False))


@config.command("init")
@click.option(
    "--output", "-o",
    default="./aloha_config.yaml",
    show_default=True,
    help="Path to write the default configuration file.",
)
def config_init(output: str) -> None:
    """Generate a default configuration file."""
    from aloha_scripts.core.config import AlohaConfig, save_config

    cfg = AlohaConfig()
    save_config(cfg, output)
    click.echo(f"Default configuration written to {output}")


# ---------------------------------------------------------------------------
# aloha dataset (group)
# ---------------------------------------------------------------------------

@main.group()
def dataset() -> None:
    """Dataset inspection, validation, and compression utilities."""


@dataset.command("info")
@click.argument("dataset_dir", type=click.Path(exists=True, file_okay=False))
def dataset_info(dataset_dir: str) -> None:
    """Show statistics for all episodes in DATASET_DIR."""
    try:
        from aloha_scripts.core.data_pipeline import DatasetStatistics
    except ImportError as exc:
        click.echo(
            f"Error: Could not import data_pipeline module ({exc}). "
            "Please install optional dependencies: pip install h5py tqdm",
            err=True,
        )
        raise SystemExit(1)

    try:
        stats = DatasetStatistics.from_directory(dataset_dir)
    except (FileNotFoundError, ValueError) as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)

    disk_mb = stats.disk_size_bytes / (1024 * 1024)

    click.echo(f"Dataset:           {dataset_dir}")
    click.echo(f"Episodes:          {stats.num_episodes}")
    click.echo(f"Total timesteps:   {stats.total_timesteps}")
    click.echo(f"Disk size:         {disk_mb:.1f} MiB")
    click.echo("")

    qs = stats.qpos_stats()
    click.echo("qpos statistics (per joint):")
    click.echo(f"  mean: {_fmt_ndarray(qs['mean'])}")
    click.echo(f"  std:  {_fmt_ndarray(qs['std'])}")
    click.echo(f"  min:  {_fmt_ndarray(qs['min'])}")
    click.echo(f"  max:  {_fmt_ndarray(qs['max'])}")
    click.echo("")

    a_s = stats.action_stats()
    click.echo("action statistics (per joint):")
    click.echo(f"  mean: {_fmt_ndarray(a_s['mean'])}")
    click.echo(f"  std:  {_fmt_ndarray(a_s['std'])}")
    click.echo(f"  min:  {_fmt_ndarray(a_s['min'])}")
    click.echo(f"  max:  {_fmt_ndarray(a_s['max'])}")


def _fmt_ndarray(arr: "numpy.ndarray", precision: int = 4) -> str:  # noqa: F821
    """Format a 1-D numpy array as a compact string."""
    import numpy as np

    with np.printoptions(precision=precision, suppress=True, linewidth=200):
        return np.array2string(arr, separator=", ")


@dataset.command("validate")
@click.argument("dataset_dir", type=click.Path(exists=True, file_okay=False))
def dataset_validate(dataset_dir: str) -> None:
    """Validate all episodes in DATASET_DIR."""
    try:
        from aloha_scripts.core.data_pipeline import validate_episode
    except ImportError as exc:
        click.echo(
            f"Error: Could not import data_pipeline module ({exc}). "
            "Please install optional dependencies: pip install h5py tqdm",
            err=True,
        )
        raise SystemExit(1)

    pattern = os.path.join(dataset_dir, "episode_*.hdf5")
    paths = sorted(glob.glob(pattern))

    if not paths:
        click.echo(f"No episode_*.hdf5 files found in {dataset_dir}", err=True)
        raise SystemExit(1)

    any_invalid = False
    for path in paths:
        filename = os.path.basename(path)
        is_valid, issues = validate_episode(path)

        if is_valid:
            click.echo(click.style(f"  ✓ {filename}", fg="green"))
        else:
            any_invalid = True
            click.echo(click.style(f"  ✗ {filename}", fg="red"))
            for issue in issues:
                click.echo(f"      - {issue}")

    click.echo("")
    if any_invalid:
        click.echo(click.style("Validation FAILED: some episodes have issues.", fg="red"))
        raise SystemExit(1)
    else:
        click.echo(click.style(f"All {len(paths)} episodes are valid.", fg="green"))


@dataset.command("compress")
@click.argument("src_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("dst_dir", type=click.Path())
@click.option(
    "--compression",
    type=click.Choice(["gzip", "lzf", "none"]),
    default="gzip",
    show_default=True,
    help="Compression algorithm for image datasets.",
)
@click.option(
    "--level",
    type=click.IntRange(1, 9),
    default=4,
    show_default=True,
    help="Compression level (gzip only, 1-9).",
)
def dataset_compress(src_dir: str, dst_dir: str, compression: str, level: int) -> None:
    """Re-compress all episodes from SRC_DIR into DST_DIR."""
    try:
        from aloha_scripts.core.data_pipeline import convert_dataset_compression
    except ImportError as exc:
        click.echo(
            f"Error: Could not import data_pipeline module ({exc}). "
            "Please install optional dependencies: pip install h5py tqdm",
            err=True,
        )
        raise SystemExit(1)

    pattern = os.path.join(src_dir, "episode_*.hdf5")
    paths = sorted(glob.glob(pattern))

    if not paths:
        click.echo(f"No episode_*.hdf5 files found in {src_dir}", err=True)
        raise SystemExit(1)

    # Map "none" CLI choice to Python None
    comp = None if compression == "none" else compression

    os.makedirs(dst_dir, exist_ok=True)

    for path in paths:
        filename = os.path.basename(path)
        dst_path = os.path.join(dst_dir, filename)
        click.echo(f"Compressing {filename} ...", nl=False)
        result = convert_dataset_compression(path, dst_path, compression=comp, level=level)
        click.echo(f" ratio={result['compression_ratio']:.2f}x")

    click.echo(f"\nDone. {len(paths)} episodes written to {dst_dir}")


# ---------------------------------------------------------------------------
# aloha health
# ---------------------------------------------------------------------------

@main.command()
def health() -> None:
    """Run system health checks for ALOHA robot operation."""
    try:
        from aloha_scripts.core.diagnostics import SystemHealthCheck
    except ImportError as exc:
        click.echo(
            f"Error: Could not import diagnostics module ({exc}). "
            "Please install optional dependencies: pip install numpy",
            err=True,
        )
        raise SystemExit(1)

    checker = SystemHealthCheck()
    results = checker.run_all_checks()

    click.echo("ALOHA System Health Check")
    click.echo("=" * 40)

    all_passed = True
    for name, passed, message in results:
        if passed:
            indicator = click.style("PASS", fg="green", bold=True)
        else:
            indicator = click.style("FAIL", fg="red", bold=True)
            all_passed = False
        click.echo(f"  [{indicator}] {name}: {message}")

    click.echo("")
    if all_passed:
        click.echo(click.style("All checks passed.", fg="green"))
    else:
        click.echo(click.style("Some checks failed.", fg="red"))
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# aloha version
# ---------------------------------------------------------------------------

@main.command()
def version() -> None:
    """Print the ALOHA version."""
    click.echo(f"aloha {__version__}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()

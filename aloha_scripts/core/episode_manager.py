"""
Episode management for ALOHA robot teleoperation datasets.

Provides discovery, inspection, reorganisation, and export of HDF5 episode
files produced during bimanual teleoperation.  Episodes are stored as
``episode_N.hdf5`` inside *dataset directories* and follow the standard ALOHA
HDF5 layout::

    /
    ├── action                        (T, 14)  float64
    ├── observations/
    │   ├── qpos                      (T, 14)  float64
    │   ├── qvel                      (T, 14)  float64
    │   ├── effort                    (T, 14)  float64
    │   └── images/
    │       ├── cam_high              (T, 480, 640, 3) uint8
    │       └── …
    attrs:
        sim   bool   – whether the episode was recorded in simulation

Usage::

    from aloha_scripts.core.episode_manager import (
        EpisodeManager,
        find_datasets,
        export_episode_to_npz,
        get_episode_metadata,
    )

    mgr = EpisodeManager("/data/aloha/sim_transfer_cube")
    print(mgr.summary())

    for ds in find_datasets("/data/aloha"):
        print(ds, EpisodeManager(ds).num_episodes)

    export_episode_to_npz("episode_0.hdf5", "episode_0.npz")
"""

from __future__ import annotations

import glob
import logging
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EPISODE_PATTERN = re.compile(r"^episode_(\d+)\.hdf5$")
_EPISODE_GLOB = "episode_*.hdf5"


# ---------------------------------------------------------------------------
# EpisodeInfo — lightweight metadata container
# ---------------------------------------------------------------------------

@dataclass
class EpisodeInfo:
    """Metadata for a single recorded episode.

    Attributes:
        path:            Absolute path to the HDF5 file.
        index:           Episode index parsed from the filename (e.g. 7 for
                         ``episode_7.hdf5``).
        num_timesteps:   Number of timesteps (T) in the episode.
        camera_names:    Sorted list of camera names stored under
                         ``/observations/images/``.
        is_sim:          ``True`` if the episode was recorded in simulation.
        file_size_bytes: Size of the HDF5 file on disk in bytes.
        created_time:    File modification time (``os.path.getmtime``).
    """

    path: str
    index: int
    num_timesteps: int
    camera_names: List[str]
    is_sim: bool
    file_size_bytes: int
    created_time: float


# ---------------------------------------------------------------------------
# EpisodeManager — discover, inspect, and reorganise episodes
# ---------------------------------------------------------------------------

class EpisodeManager:
    """Manage a directory of ``episode_N.hdf5`` files.

    Parameters:
        dataset_dir: Path to the directory containing episode files.

    The manager lazily scans the directory on first access and caches
    results.  Call :meth:`scan` to force a refresh.
    """

    def __init__(self, dataset_dir: str) -> None:
        self._dataset_dir = os.path.abspath(dataset_dir)
        if not os.path.isdir(self._dataset_dir):
            raise FileNotFoundError(
                f"Dataset directory does not exist: {self._dataset_dir}"
            )
        self._episodes: Optional[List[EpisodeInfo]] = None

    # -- scanning --------------------------------------------------------

    def scan(self) -> List[EpisodeInfo]:
        """Discover all ``episode_*.hdf5`` files and read their metadata.

        Returns:
            Sorted list of :class:`EpisodeInfo` ordered by episode index.
        """
        results: List[EpisodeInfo] = []
        pattern = os.path.join(self._dataset_dir, _EPISODE_GLOB)

        for filepath in sorted(glob.glob(pattern)):
            basename = os.path.basename(filepath)
            match = _EPISODE_PATTERN.match(basename)
            if match is None:
                continue

            index = int(match.group(1))
            try:
                info = _read_episode_info(filepath, index)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Skipping corrupt or unreadable episode %s: %s",
                    filepath,
                    exc,
                )
                continue
            results.append(info)

        results.sort(key=lambda e: e.index)
        self._episodes = results
        return list(results)

    # -- properties ------------------------------------------------------

    @property
    def episodes(self) -> List[EpisodeInfo]:
        """Cached list of discovered episodes (runs :meth:`scan` on first access)."""
        if self._episodes is None:
            self.scan()
        assert self._episodes is not None  # for type-checker
        return list(self._episodes)

    @property
    def num_episodes(self) -> int:
        """Number of episodes in the dataset directory."""
        return len(self.episodes)

    # -- single-episode access -------------------------------------------

    def get_episode(self, index: int) -> EpisodeInfo:
        """Return :class:`EpisodeInfo` for the episode with *index*.

        Raises:
            ValueError: If no episode with the given index exists.
        """
        for ep in self.episodes:
            if ep.index == index:
                return ep
        raise ValueError(
            f"No episode with index {index} in {self._dataset_dir}"
        )

    # -- index helpers ---------------------------------------------------

    def next_index(self) -> int:
        """Return the next available episode index.

        This is ``max(index) + 1`` among existing episodes, or ``0`` when the
        directory is empty.
        """
        eps = self.episodes
        if not eps:
            return 0
        return max(e.index for e in eps) + 1

    # -- mutating operations ---------------------------------------------

    def delete_episode(self, index: int) -> None:
        """Delete the episode file for *index* from disk.

        Raises:
            ValueError: If no episode with the given index exists.
        """
        ep = self.get_episode(index)
        try:
            os.remove(ep.path)
        except OSError as exc:
            raise ValueError(
                f"Failed to delete {ep.path}: {exc}"
            ) from exc
        logger.info("Deleted episode %d: %s", index, ep.path)
        # Invalidate cache so next access re-scans.
        self._episodes = None

    def rename_episode(self, old_index: int, new_index: int) -> None:
        """Rename ``episode_{old_index}.hdf5`` → ``episode_{new_index}.hdf5``.

        Raises:
            ValueError: If *old_index* does not exist or *new_index* already
                exists.
        """
        ep = self.get_episode(old_index)

        new_name = f"episode_{new_index}.hdf5"
        new_path = os.path.join(self._dataset_dir, new_name)

        if os.path.exists(new_path):
            raise ValueError(
                f"Cannot rename: target {new_path} already exists"
            )

        os.rename(ep.path, new_path)
        logger.info(
            "Renamed episode %d → %d (%s)", old_index, new_index, new_path
        )
        # Invalidate cache.
        self._episodes = None

    def reindex(self) -> None:
        """Renumber all episodes to be contiguous starting from 0.

        Episodes are sorted by their current index and renamed to
        ``episode_0.hdf5``, ``episode_1.hdf5``, … using a two-pass approach
        (first to temporary names, then to final names) to avoid collisions.
        """
        eps = self.episodes
        if not eps:
            return

        # Pass 1: rename to temporary names to avoid collisions.
        tmp_paths: List[Tuple[str, int]] = []
        for new_idx, ep in enumerate(eps):
            tmp_name = f"_tmp_episode_{new_idx}.hdf5"
            tmp_path = os.path.join(self._dataset_dir, tmp_name)
            os.rename(ep.path, tmp_path)
            tmp_paths.append((tmp_path, new_idx))

        # Pass 2: rename from temporary to final names.
        for tmp_path, new_idx in tmp_paths:
            final_name = f"episode_{new_idx}.hdf5"
            final_path = os.path.join(self._dataset_dir, final_name)
            os.rename(tmp_path, final_path)

        logger.info(
            "Reindexed %d episodes in %s", len(eps), self._dataset_dir
        )
        # Invalidate cache.
        self._episodes = None

    # -- aggregate statistics --------------------------------------------

    def total_disk_usage(self) -> int:
        """Total size of all episode files in bytes."""
        return sum(e.file_size_bytes for e in self.episodes)

    def total_timesteps(self) -> int:
        """Sum of timesteps across all episodes."""
        return sum(e.num_timesteps for e in self.episodes)

    # -- human-readable summary ------------------------------------------

    def summary(self) -> str:
        """Return a formatted multi-line summary of the dataset.

        Example::

            Dataset: /data/aloha/sim_transfer_cube
            Episodes:     12
            Timesteps:  6000 (avg 500/episode)
            Disk usage: 2.34 GB
            Cameras:    cam_high, cam_low, cam_left_wrist, cam_right_wrist
            Simulation: True
            Indices:    0–11
        """
        eps = self.episodes
        if not eps:
            return (
                f"Dataset: {self._dataset_dir}\n"
                f"Episodes:     0\n"
                f"  (empty dataset)"
            )

        total_ts = self.total_timesteps()
        avg_ts = total_ts / len(eps) if eps else 0
        disk = self.total_disk_usage()

        # Collect unique camera names across episodes.
        all_cams: set[str] = set()
        for e in eps:
            all_cams.update(e.camera_names)
        cam_str = ", ".join(sorted(all_cams)) if all_cams else "(none)"

        # Determine sim flag (majority vote).
        sim_count = sum(1 for e in eps if e.is_sim)
        is_sim = sim_count > len(eps) // 2

        min_idx = min(e.index for e in eps)
        max_idx = max(e.index for e in eps)
        idx_str = str(min_idx) if min_idx == max_idx else f"{min_idx}–{max_idx}"

        return (
            f"Dataset: {self._dataset_dir}\n"
            f"Episodes:     {len(eps)}\n"
            f"Timesteps:  {total_ts} (avg {avg_ts:.0f}/episode)\n"
            f"Disk usage: {_format_bytes(disk)}\n"
            f"Cameras:    {cam_str}\n"
            f"Simulation: {is_sim}\n"
            f"Indices:    {idx_str}"
        )

    # -- dunder ----------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"EpisodeManager(dataset_dir={self._dataset_dir!r}, "
            f"num_episodes={self.num_episodes})"
        )

    def __len__(self) -> int:
        return self.num_episodes


# ---------------------------------------------------------------------------
# Module-level utility functions
# ---------------------------------------------------------------------------

def find_datasets(root_dir: str) -> List[str]:
    """Recursively find directories that contain ``episode_*.hdf5`` files.

    Parameters:
        root_dir: Root directory to start the search from.

    Returns:
        Sorted list of absolute paths to dataset directories.
    """
    root_dir = os.path.abspath(root_dir)
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")

    dataset_dirs: set[str] = set()
    for dirpath, _dirnames, filenames in os.walk(root_dir):
        for fname in filenames:
            if _EPISODE_PATTERN.match(fname):
                dataset_dirs.add(os.path.abspath(dirpath))
                break  # one match is enough for this directory

    return sorted(dataset_dirs)


def export_episode_to_npz(hdf5_path: str, output_path: str) -> None:
    """Convert an HDF5 episode to a lightweight ``.npz`` archive.

    Only joint-level arrays (``qpos``, ``qvel``, ``effort``, ``action``) are
    exported — images are omitted to keep the file small.

    Parameters:
        hdf5_path:   Path to the source ``episode_N.hdf5``.
        output_path: Destination ``.npz`` path.

    Raises:
        FileNotFoundError: If *hdf5_path* does not exist.
        ValueError:        If the file cannot be read or is missing required
                           datasets.
    """
    hdf5_path = os.path.abspath(hdf5_path)
    if not os.path.isfile(hdf5_path):
        raise FileNotFoundError(f"Episode file not found: {hdf5_path}")

    try:
        with h5py.File(hdf5_path, "r") as f:
            arrays: Dict[str, np.ndarray] = {}

            for key in ("qpos", "qvel", "effort"):
                dataset_key = f"/observations/{key}"
                if dataset_key in f:
                    arrays[key] = f[dataset_key][:]

            if "/action" in f:
                arrays["action"] = f["/action"][:]

            if not arrays:
                raise ValueError(
                    f"No recognised datasets found in {hdf5_path}"
                )

            # Include sim flag as a 0-d array so it survives the npz round-trip.
            arrays["is_sim"] = np.array(
                bool(f.attrs.get("sim", False))
            )

    except OSError as exc:
        raise ValueError(
            f"Failed to read HDF5 file {hdf5_path}: {exc}"
        ) from exc

    # Ensure output directory exists.
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    np.savez(output_path, **arrays)
    logger.info("Exported %s → %s", hdf5_path, output_path)


def get_episode_metadata(path: str) -> dict:
    """Quickly read episode metadata without loading full arrays.

    Parameters:
        path: Path to an ``episode_N.hdf5`` file.

    Returns:
        Dictionary with keys:

        - ``num_timesteps`` *(int)*
        - ``camera_names`` *(List[str])*
        - ``is_sim`` *(bool)*
        - ``shapes`` *(Dict[str, Tuple[int, ...]])*

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError:        If the file is corrupt or unreadable.
    """
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Episode file not found: {path}")

    try:
        with h5py.File(path, "r") as f:
            is_sim = bool(f.attrs.get("sim", False))

            shapes: Dict[str, Tuple[int, ...]] = {}
            num_timesteps = 0

            # Observations.
            for key in ("qpos", "qvel", "effort"):
                ds_path = f"/observations/{key}"
                if ds_path in f:
                    shape = f[ds_path].shape
                    shapes[key] = shape
                    num_timesteps = max(num_timesteps, shape[0])

            # Action.
            if "/action" in f:
                shapes["action"] = f["/action"].shape
                num_timesteps = max(num_timesteps, f["/action"].shape[0])

            # Camera names.
            camera_names: List[str] = []
            images_grp = f.get("/observations/images")
            if images_grp is not None:
                for cam_name in sorted(images_grp.keys()):
                    camera_names.append(cam_name)
                    shapes[f"images/{cam_name}"] = images_grp[cam_name].shape

    except OSError as exc:
        raise ValueError(
            f"Failed to read HDF5 file {path}: {exc}"
        ) from exc

    return {
        "num_timesteps": num_timesteps,
        "camera_names": camera_names,
        "is_sim": is_sim,
        "shapes": shapes,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_episode_info(filepath: str, index: int) -> EpisodeInfo:
    """Read metadata from a single HDF5 episode file.

    Parameters:
        filepath: Absolute path to the HDF5 file.
        index:    Episode index parsed from the filename.

    Returns:
        Populated :class:`EpisodeInfo`.

    Raises:
        OSError / ValueError on read failures (caller should handle).
    """
    file_size = os.path.getsize(filepath)
    created_time = os.path.getmtime(filepath)

    with h5py.File(filepath, "r") as f:
        is_sim = bool(f.attrs.get("sim", False))

        # Determine timestep count from the first available dataset.
        num_timesteps = 0
        for ds_path in (
            "/observations/qpos",
            "/observations/qvel",
            "/action",
        ):
            if ds_path in f:
                num_timesteps = f[ds_path].shape[0]
                break

        # Camera names.
        camera_names: List[str] = []
        images_grp = f.get("/observations/images")
        if images_grp is not None:
            camera_names = sorted(images_grp.keys())

    return EpisodeInfo(
        path=os.path.abspath(filepath),
        index=index,
        num_timesteps=num_timesteps,
        camera_names=camera_names,
        is_sim=is_sim,
        file_size_bytes=file_size,
        created_time=created_time,
    )


def _format_bytes(size: int) -> str:
    """Format a byte count as a human-readable string.

    Examples::

        >>> _format_bytes(1023)
        '1023.00 B'
        >>> _format_bytes(1024)
        '1.00 KB'
        >>> _format_bytes(2_500_000_000)
        '2.33 GB'
    """
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"

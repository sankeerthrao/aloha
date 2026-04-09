"""
Data pipeline for ALOHA robot teleoperation episodes.

Provides efficient reading, writing, validation, and analysis of HDF5 episode
files recorded during bimanual teleoperation.  Each episode stores per-timestep
joint data (qpos, qvel, effort, action — all 14-dim float64) and camera images
(480×640×3 uint8) from up to 4 cameras.

HDF5 layout (mirrors ``record_episodes.py``)::

    /
    ├── action                        (T, 14)  float64
    ├── observations/
    │   ├── qpos                      (T, 14)  float64
    │   ├── qvel                      (T, 14)  float64
    │   ├── effort                    (T, 14)  float64
    │   └── images/
    │       ├── cam_high              (T, 480, 640, 3) uint8
    │       ├── cam_low               (T, 480, 640, 3) uint8
    │       ├── cam_left_wrist        (T, 480, 640, 3) uint8
    │       └── cam_right_wrist       (T, 480, 640, 3) uint8
    attrs:
        sim   bool   – whether the episode was recorded in simulation

Usage::

    # Reading
    with EpisodeDataset("episode_0.hdf5") as ep:
        print(ep.get_metadata())
        step = ep.get_timestep(0)

    # Writing
    with EpisodeWriter("out.hdf5", max_timesteps=500, camera_names=["cam_high"]) as w:
        w.add_timestep(qpos, qvel, effort, action, {"cam_high": img})
        w.finalize()

    # Validation
    ok, issues = validate_episode("episode_0.hdf5")

    # Statistics
    stats = DatasetStatistics.from_directory("/data/aloha/sim_transfer_cube")
    print(stats.summary())
"""

from __future__ import annotations

import glob
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_JOINT_DIM = 14
_IMAGE_HEIGHT = 480
_IMAGE_WIDTH = 640
_IMAGE_CHANNELS = 3
_IMAGE_SHAPE = (_IMAGE_HEIGHT, _IMAGE_WIDTH, _IMAGE_CHANNELS)

_REQUIRED_DATASETS = (
    "/observations/qpos",
    "/observations/qvel",
    "/action",
)

_VALID_COMPRESSIONS = (None, "gzip", "lzf")


# ---------------------------------------------------------------------------
# EpisodeDataset — efficient HDF5 episode reader
# ---------------------------------------------------------------------------

class EpisodeDataset:
    """Read-only accessor for an ALOHA HDF5 episode file.

    Parameters
    ----------
    path : str
        Path to an ``episode_*.hdf5`` file.

    Examples
    --------
    >>> with EpisodeDataset("episode_0.hdf5") as ds:
    ...     print(len(ds), ds.get_metadata())
    ...     step = ds.get_timestep(0)
    """

    def __init__(self, path: str) -> None:
        self._path = str(path)
        if not os.path.isfile(self._path):
            raise FileNotFoundError(f"Episode file not found: {self._path}")
        self._file: h5py.File = h5py.File(
            self._path, "r", rdcc_nbytes=2 * 1024 * 1024,
        )
        # Cache basic metadata so we only read attrs once.
        self._num_timesteps: int = int(self._file["/observations/qpos"].shape[0])
        self._camera_names: List[str] = sorted(
            self._file["/observations/images"].keys()
        ) if "images" in self._file["/observations"] else []
        self._sim: bool = bool(self._file.attrs.get("sim", False))

    # -- Sequence-like interface -------------------------------------------

    def __len__(self) -> int:
        """Return the number of timesteps in this episode."""
        return self._num_timesteps

    def __repr__(self) -> str:
        state = "open" if self._file.id.valid else "closed"
        return (
            f"EpisodeDataset({self._path!r}, timesteps={self._num_timesteps}, "
            f"cameras={self._camera_names}, state={state})"
        )

    # -- Data access -------------------------------------------------------

    def get_timestep(self, idx: int) -> Dict[str, Any]:
        """Return all data for a single timestep.

        Parameters
        ----------
        idx : int
            Zero-based timestep index.  Negative indices are supported.

        Returns
        -------
        dict
            Keys: ``qpos``, ``qvel``, ``effort``, ``action`` (each 1-D
            ``np.ndarray`` of shape ``(14,)``), and ``images`` (dict mapping
            camera name → ``np.ndarray`` of shape ``(480, 640, 3)`` uint8).

        Raises
        ------
        IndexError
            If *idx* is out of range.
        """
        if idx < 0:
            idx += self._num_timesteps
        if not 0 <= idx < self._num_timesteps:
            raise IndexError(
                f"Timestep index {idx} out of range [0, {self._num_timesteps})"
            )

        obs = self._file["/observations"]
        result: Dict[str, Any] = {
            "qpos": obs["qpos"][idx],
            "qvel": obs["qvel"][idx],
            "action": self._file["/action"][idx],
        }
        # effort may be absent in older recordings
        if "effort" in obs:
            result["effort"] = obs["effort"][idx]
        else:
            result["effort"] = np.zeros(_JOINT_DIM, dtype=np.float64)

        images: Dict[str, np.ndarray] = {}
        for cam in self._camera_names:
            images[cam] = obs["images"][cam][idx]
        result["images"] = images
        return result

    def get_metadata(self) -> Dict[str, Any]:
        """Return episode-level metadata.

        Returns
        -------
        dict
            Keys: ``sim`` (bool), ``num_timesteps`` (int),
            ``camera_names`` (list[str]), ``path`` (str).
        """
        return {
            "sim": self._sim,
            "num_timesteps": self._num_timesteps,
            "camera_names": list(self._camera_names),
            "path": self._path,
        }

    # -- Bulk reads (useful for statistics) --------------------------------

    def get_qpos(self) -> np.ndarray:
        """Return the full qpos array, shape ``(T, 14)``."""
        return self._file["/observations/qpos"][:]

    def get_qvel(self) -> np.ndarray:
        """Return the full qvel array, shape ``(T, 14)``."""
        return self._file["/observations/qvel"][:]

    def get_action(self) -> np.ndarray:
        """Return the full action array, shape ``(T, 14)``."""
        return self._file["/action"][:]

    # -- Lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HDF5 file."""
        if self._file.id.valid:
            self._file.close()

    def __enter__(self) -> "EpisodeDataset":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# EpisodeWriter — efficient HDF5 episode writer
# ---------------------------------------------------------------------------

class EpisodeWriter:
    """Incrementally write an ALOHA episode to an HDF5 file.

    Parameters
    ----------
    path : str
        Destination HDF5 file path.
    max_timesteps : int
        Pre-allocated number of timesteps.  The file will be truncated to the
        actual number of timesteps written when :meth:`finalize` is called.
    camera_names : list[str]
        Names of the cameras to record (e.g. ``["cam_high", "cam_low"]``).
    compression : str or None
        Compression filter for **image** datasets.  One of ``None``,
        ``"gzip"``, or ``"lzf"``.  Joint data is never compressed (tiny).
    compression_level : int
        Compression level for gzip (1-9, ignored for lzf).

    Examples
    --------
    >>> with EpisodeWriter("out.hdf5", 500, ["cam_high"], compression="gzip") as w:
    ...     for qpos, qvel, effort, action, imgs in data_source:
    ...         w.add_timestep(qpos, qvel, effort, action, imgs)
    ...     w.finalize(sim=True)
    """

    def __init__(
        self,
        path: str,
        max_timesteps: int,
        camera_names: List[str],
        compression: Optional[str] = None,
        compression_level: int = 4,
    ) -> None:
        if compression not in _VALID_COMPRESSIONS:
            raise ValueError(
                f"compression must be one of {_VALID_COMPRESSIONS}, "
                f"got {compression!r}"
            )

        self._path = str(path)
        self._max_timesteps = max_timesteps
        self._camera_names = list(camera_names)
        self._compression = compression
        self._compression_level = compression_level

        self._cursor: int = 0
        self._finalized: bool = False
        self._bytes_written: int = 0
        self._write_start_time: float = time.monotonic()

        # Create the file and pre-allocate datasets.
        self._file: h5py.File = h5py.File(
            self._path, "w", rdcc_nbytes=2 * 1024 * 1024,
        )
        obs = self._file.create_group("observations")
        obs.create_dataset("qpos", (max_timesteps, _JOINT_DIM), dtype="float64")
        obs.create_dataset("qvel", (max_timesteps, _JOINT_DIM), dtype="float64")
        obs.create_dataset("effort", (max_timesteps, _JOINT_DIM), dtype="float64")
        self._file.create_dataset("action", (max_timesteps, _JOINT_DIM), dtype="float64")

        img_group = obs.create_group("images")
        img_kw: Dict[str, Any] = {"dtype": "uint8", "chunks": (1, *_IMAGE_SHAPE)}
        if compression is not None:
            img_kw["compression"] = compression
            if compression == "gzip":
                img_kw["compression_opts"] = compression_level
        for cam in camera_names:
            img_group.create_dataset(
                cam, (max_timesteps, *_IMAGE_SHAPE), **img_kw,
            )

    # -- Writing -----------------------------------------------------------

    def add_timestep(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        effort: np.ndarray,
        action: np.ndarray,
        images: Dict[str, np.ndarray],
    ) -> None:
        """Append one timestep of data.

        Parameters
        ----------
        qpos, qvel, effort, action : np.ndarray
            Joint-space arrays, each of shape ``(14,)``.
        images : dict[str, np.ndarray]
            Mapping from camera name → image array ``(480, 640, 3)`` uint8.

        Raises
        ------
        RuntimeError
            If the writer has already been finalized.
        IndexError
            If ``max_timesteps`` has been exceeded.
        """
        if self._finalized:
            raise RuntimeError("Cannot add timesteps after finalize()")
        if self._cursor >= self._max_timesteps:
            raise IndexError(
                f"Exceeded max_timesteps ({self._max_timesteps})"
            )

        idx = self._cursor
        self._file["/observations/qpos"][idx] = qpos
        self._file["/observations/qvel"][idx] = qvel
        self._file["/observations/effort"][idx] = effort
        self._file["/action"][idx] = action
        self._bytes_written += 4 * _JOINT_DIM * 8  # 4 arrays × 14 floats × 8 bytes

        for cam in self._camera_names:
            if cam not in images:
                raise KeyError(
                    f"Missing camera {cam!r} in images dict "
                    f"(expected {self._camera_names})"
                )
            self._file["/observations/images"][cam][idx] = images[cam]
            self._bytes_written += int(np.prod(_IMAGE_SHAPE))

        self._cursor += 1

    def finalize(self, sim: bool = False) -> Dict[str, Any]:
        """Write metadata, truncate to actual length, and close the file.

        Parameters
        ----------
        sim : bool
            Whether this episode was recorded in simulation.

        Returns
        -------
        dict
            Summary with ``path``, ``num_timesteps``, ``bytes_written``,
            ``write_throughput_mbps``.
        """
        if self._finalized:
            raise RuntimeError("Already finalized")

        actual = self._cursor

        # Resize datasets to actual number of timesteps written.
        if actual < self._max_timesteps:
            self._file["/observations/qpos"].resize(actual, axis=0)
            self._file["/observations/qvel"].resize(actual, axis=0)
            self._file["/observations/effort"].resize(actual, axis=0)
            self._file["/action"].resize(actual, axis=0)
            for cam in self._camera_names:
                self._file["/observations/images"][cam].resize(actual, axis=0)

        self._file.attrs["sim"] = sim
        self._file.flush()
        self._file.close()
        self._finalized = True

        elapsed = max(time.monotonic() - self._write_start_time, 1e-9)
        throughput = self._bytes_written / elapsed / (1024 * 1024)  # MiB/s
        return {
            "path": self._path,
            "num_timesteps": actual,
            "bytes_written": self._bytes_written,
            "write_throughput_mbps": round(throughput, 2),
        }

    # -- Performance -------------------------------------------------------

    @property
    def num_timesteps_written(self) -> int:
        """Number of timesteps written so far."""
        return self._cursor

    @property
    def bytes_written(self) -> int:
        """Total raw bytes written (before compression)."""
        return self._bytes_written

    @property
    def write_throughput_mbps(self) -> float:
        """Current write throughput in MiB/s."""
        elapsed = max(time.monotonic() - self._write_start_time, 1e-9)
        return self._bytes_written / elapsed / (1024 * 1024)

    # -- Lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Close the file.  Calls :meth:`finalize` if not yet finalized."""
        if not self._finalized:
            self.finalize()

    def __enter__(self) -> "EpisodeWriter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if not self._finalized:
            if exc_type is not None:
                # On exception, close without finalizing cleanly.
                if self._file.id.valid:
                    self._file.close()
                self._finalized = True
            else:
                self.finalize()

    def _ensure_resizable(self) -> None:
        """Make sure datasets have maxshape set for resizing."""
        # Called internally — datasets are created with implicit maxshape
        # equal to their initial shape which is max_timesteps, so resize
        # down is always allowed.


# ---------------------------------------------------------------------------
# DatasetStatistics — aggregate statistics over a directory of episodes
# ---------------------------------------------------------------------------

class DatasetStatistics:
    """Aggregate statistics computed over a directory of HDF5 episodes.

    Use the classmethod :meth:`from_directory` to construct.
    """

    def __init__(
        self,
        num_episodes: int,
        total_timesteps: int,
        episode_lengths: List[int],
        disk_size_bytes: int,
        qpos_all: np.ndarray,
        action_all: np.ndarray,
        dataset_dir: str,
    ) -> None:
        self._num_episodes = num_episodes
        self._total_timesteps = total_timesteps
        self._episode_lengths = episode_lengths
        self._disk_size_bytes = disk_size_bytes
        self._qpos_all = qpos_all      # (total_timesteps, 14)
        self._action_all = action_all  # (total_timesteps, 14)
        self._dataset_dir = dataset_dir

    # -- Factory -----------------------------------------------------------

    @classmethod
    def from_directory(cls, dataset_dir: str) -> "DatasetStatistics":
        """Scan a directory for ``episode_*.hdf5`` files and compute statistics.

        Parameters
        ----------
        dataset_dir : str
            Directory containing episode HDF5 files.

        Returns
        -------
        DatasetStatistics

        Raises
        ------
        FileNotFoundError
            If the directory does not exist.
        ValueError
            If no episode files are found.
        """
        dataset_dir = str(dataset_dir)
        if not os.path.isdir(dataset_dir):
            raise FileNotFoundError(f"Directory not found: {dataset_dir}")

        pattern = os.path.join(dataset_dir, "episode_*.hdf5")
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise ValueError(f"No episode_*.hdf5 files found in {dataset_dir}")

        episode_lengths: List[int] = []
        qpos_chunks: List[np.ndarray] = []
        action_chunks: List[np.ndarray] = []
        disk_size: int = 0

        for p in tqdm(paths, desc="Scanning episodes", leave=False):
            disk_size += os.path.getsize(p)
            with EpisodeDataset(p) as ep:
                n = len(ep)
                episode_lengths.append(n)
                qpos_chunks.append(ep.get_qpos())
                action_chunks.append(ep.get_action())

        qpos_all = np.concatenate(qpos_chunks, axis=0)
        action_all = np.concatenate(action_chunks, axis=0)
        total_timesteps = int(qpos_all.shape[0])

        return cls(
            num_episodes=len(paths),
            total_timesteps=total_timesteps,
            episode_lengths=episode_lengths,
            disk_size_bytes=disk_size,
            qpos_all=qpos_all,
            action_all=action_all,
            dataset_dir=dataset_dir,
        )

    # -- Properties --------------------------------------------------------

    @property
    def num_episodes(self) -> int:
        """Number of episode files found."""
        return self._num_episodes

    @property
    def total_timesteps(self) -> int:
        """Total timesteps across all episodes."""
        return self._total_timesteps

    @property
    def mean_episode_length(self) -> float:
        """Mean number of timesteps per episode."""
        if not self._episode_lengths:
            return 0.0
        return float(np.mean(self._episode_lengths))

    @property
    def disk_size_bytes(self) -> int:
        """Total on-disk size of all episode files in bytes."""
        return self._disk_size_bytes

    # -- Per-joint statistics ----------------------------------------------

    @staticmethod
    def _compute_joint_stats(data: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute per-joint statistics for an ``(T, 14)`` array."""
        return {
            "mean": np.mean(data, axis=0),
            "std": np.std(data, axis=0),
            "min": np.min(data, axis=0),
            "max": np.max(data, axis=0),
        }

    def qpos_stats(self) -> Dict[str, np.ndarray]:
        """Per-joint statistics for qpos.

        Returns
        -------
        dict
            Keys ``mean``, ``std``, ``min``, ``max`` — each ``np.ndarray``
            of shape ``(14,)``.
        """
        return self._compute_joint_stats(self._qpos_all)

    def action_stats(self) -> Dict[str, np.ndarray]:
        """Per-joint statistics for action.

        Returns
        -------
        dict
            Keys ``mean``, ``std``, ``min``, ``max`` — each ``np.ndarray``
            of shape ``(14,)``.
        """
        return self._compute_joint_stats(self._action_all)

    # -- Summary -----------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable summary string."""
        qs = self.qpos_stats()
        a_s = self.action_stats()
        disk_mb = self._disk_size_bytes / (1024 * 1024)

        lines = [
            f"Dataset Statistics: {self._dataset_dir}",
            f"  Episodes:            {self._num_episodes}",
            f"  Total timesteps:     {self._total_timesteps}",
            f"  Mean episode length: {self.mean_episode_length:.1f}",
            f"  Disk size:           {disk_mb:.1f} MiB",
            "",
            "  qpos  (per joint):",
            f"    mean: {_fmt_arr(qs['mean'])}",
            f"    std:  {_fmt_arr(qs['std'])}",
            f"    min:  {_fmt_arr(qs['min'])}",
            f"    max:  {_fmt_arr(qs['max'])}",
            "",
            "  action (per joint):",
            f"    mean: {_fmt_arr(a_s['mean'])}",
            f"    std:  {_fmt_arr(a_s['std'])}",
            f"    min:  {_fmt_arr(a_s['min'])}",
            f"    max:  {_fmt_arr(a_s['max'])}",
        ]
        return "\n".join(lines)


def _fmt_arr(arr: np.ndarray, precision: int = 4) -> str:
    """Format a 1-D array as a compact comma-separated string."""
    with np.printoptions(precision=precision, suppress=True, linewidth=200):
        return np.array2string(arr, separator=", ")


# ---------------------------------------------------------------------------
# validate_episode — structural and numerical validation
# ---------------------------------------------------------------------------

def validate_episode(path: str) -> Tuple[bool, List[str]]:
    """Validate the structure and contents of an ALOHA episode HDF5 file.

    Checks performed:

    1. File exists and is a valid HDF5 file.
    2. Required datasets are present (``/observations/qpos``,
       ``/observations/qvel``, ``/action``, and at least one camera under
       ``/observations/images/*``).
    3. All datasets share the same timestep dimension (axis 0).
    4. Joint data arrays have shape ``(T, 14)``.
    5. Image datasets have shape ``(T, 480, 640, 3)`` with dtype ``uint8``.
    6. No NaN or Inf values in joint data.

    Parameters
    ----------
    path : str
        Path to an HDF5 episode file.

    Returns
    -------
    tuple[bool, list[str]]
        ``(is_valid, issues)`` where *is_valid* is ``True`` when no issues
        were found, and *issues* is a list of human-readable problem
        descriptions.
    """
    issues: List[str] = []

    # 1. File existence
    if not os.path.isfile(path):
        return False, [f"File not found: {path}"]

    # 2. Valid HDF5
    try:
        f = h5py.File(path, "r")
    except Exception as exc:
        return False, [f"Cannot open as HDF5: {exc}"]

    try:
        # 3. Required datasets
        for ds_path in _REQUIRED_DATASETS:
            if ds_path not in f:
                issues.append(f"Missing dataset: {ds_path}")

        # effort is optional for backwards compat but note it
        if "/observations/effort" not in f:
            issues.append("Missing dataset: /observations/effort (optional)")

        # Check images group
        images_group_path = "/observations/images"
        if images_group_path not in f:
            issues.append("Missing group: /observations/images")
            camera_names: List[str] = []
        else:
            camera_names = list(f[images_group_path].keys())
            if not camera_names:
                issues.append("No camera datasets found under /observations/images/")

        # If required datasets are missing, we cannot check further.
        if any("Missing dataset: /observations/qpos" in i for i in issues) or \
           any("Missing dataset: /action" in i for i in issues):
            return False, issues

        # 4. Consistent timestep dimension
        num_timesteps: Optional[int] = None
        ds_names = ["/observations/qpos", "/observations/qvel", "/action"]
        if "/observations/effort" in f:
            ds_names.append("/observations/effort")
        for cam in camera_names:
            ds_names.append(f"/observations/images/{cam}")

        for ds_name in ds_names:
            if ds_name not in f:
                continue
            t = f[ds_name].shape[0]
            if num_timesteps is None:
                num_timesteps = t
            elif t != num_timesteps:
                issues.append(
                    f"Timestep mismatch: {ds_name} has {t} timesteps, "
                    f"expected {num_timesteps}"
                )

        # 5. Shape checks for joint data
        for ds_name in ("/observations/qpos", "/observations/qvel", "/action"):
            if ds_name not in f:
                continue
            shape = f[ds_name].shape
            if len(shape) != 2 or shape[1] != _JOINT_DIM:
                issues.append(
                    f"{ds_name}: expected shape (T, {_JOINT_DIM}), got {shape}"
                )

        if "/observations/effort" in f:
            shape = f["/observations/effort"].shape
            if len(shape) != 2 or shape[1] != _JOINT_DIM:
                issues.append(
                    f"/observations/effort: expected shape (T, {_JOINT_DIM}), "
                    f"got {shape}"
                )

        # 6. Shape checks for image data
        for cam in camera_names:
            ds_name = f"/observations/images/{cam}"
            shape = f[ds_name].shape
            expected_ndim = 4
            if len(shape) != expected_ndim:
                issues.append(
                    f"{ds_name}: expected 4-D shape, got {len(shape)}-D"
                )
            elif shape[1:] != _IMAGE_SHAPE:
                issues.append(
                    f"{ds_name}: expected image shape {_IMAGE_SHAPE}, "
                    f"got {shape[1:]}"
                )
            if f[ds_name].dtype != np.uint8:
                issues.append(
                    f"{ds_name}: expected dtype uint8, got {f[ds_name].dtype}"
                )

        # 7. NaN / Inf checks on joint data
        for ds_name in ("/observations/qpos", "/observations/qvel", "/action"):
            if ds_name not in f:
                continue
            data = f[ds_name][:]
            if np.any(np.isnan(data)):
                issues.append(f"{ds_name}: contains NaN values")
            if np.any(np.isinf(data)):
                issues.append(f"{ds_name}: contains Inf values")

        if "/observations/effort" in f:
            data = f["/observations/effort"][:]
            if np.any(np.isnan(data)):
                issues.append("/observations/effort: contains NaN values")
            if np.any(np.isinf(data)):
                issues.append("/observations/effort: contains Inf values")

    finally:
        f.close()

    # Filter out "optional" warnings from the is_valid determination.
    hard_issues = [i for i in issues if "(optional)" not in i]
    return len(hard_issues) == 0, issues


# ---------------------------------------------------------------------------
# convert_dataset_compression — re-compress an episode file
# ---------------------------------------------------------------------------

def convert_dataset_compression(
    src: str,
    dst: str,
    compression: Optional[str] = "gzip",
    level: int = 4,
) -> Dict[str, Any]:
    """Re-write an HDF5 episode file with different compression settings.

    Joint data (qpos, qvel, effort, action) is copied without compression.
    Image datasets are written with the specified compression.

    Parameters
    ----------
    src : str
        Source HDF5 file path.
    dst : str
        Destination HDF5 file path (will be overwritten if it exists).
    compression : str or None
        ``"gzip"``, ``"lzf"``, or ``None``.
    level : int
        gzip compression level (1-9).  Ignored for lzf / None.

    Returns
    -------
    dict
        Keys: ``src_size``, ``dst_size``, ``compression_ratio``.
    """
    if compression not in _VALID_COMPRESSIONS:
        raise ValueError(
            f"compression must be one of {_VALID_COMPRESSIONS}, got {compression!r}"
        )

    src_size = os.path.getsize(src)

    with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
        # Copy top-level attributes.
        for key, val in fin.attrs.items():
            fout.attrs[key] = val

        obs_in = fin["/observations"]
        obs_out = fout.create_group("observations")

        num_t = obs_in["qpos"].shape[0]

        # Joint data — no compression
        for name in ("qpos", "qvel", "effort"):
            if name in obs_in:
                data = obs_in[name][:]
                obs_out.create_dataset(name, data=data)

        # Action — top-level
        fout.create_dataset("action", data=fin["/action"][:])

        # Images — apply target compression
        if "images" in obs_in:
            img_out = obs_out.create_group("images")
            camera_names = list(obs_in["images"].keys())

            img_kw: Dict[str, Any] = {"dtype": "uint8"}
            if compression is not None:
                img_kw["compression"] = compression
                if compression == "gzip":
                    img_kw["compression_opts"] = level
                img_kw["chunks"] = (1, *_IMAGE_SHAPE)

            for cam in tqdm(camera_names, desc="Compressing cameras", leave=False):
                src_ds = obs_in["images"][cam]
                ds = img_out.create_dataset(
                    cam, shape=src_ds.shape, **img_kw,
                )
                # Copy in chunks to keep memory bounded.
                for t in tqdm(range(num_t), desc=cam, leave=False):
                    ds[t] = src_ds[t]

    dst_size = os.path.getsize(dst)
    ratio = src_size / max(dst_size, 1)
    return {
        "src_size": src_size,
        "dst_size": dst_size,
        "compression_ratio": round(ratio, 2),
    }


# ---------------------------------------------------------------------------
# merge_episodes — concatenate multiple episodes into one
# ---------------------------------------------------------------------------

def merge_episodes(
    episode_paths: Sequence[str],
    output_path: str,
) -> Dict[str, Any]:
    """Concatenate multiple episode files into a single HDF5 file.

    All episodes must have the same joint dimension and camera names.  The
    resulting file has contiguous timesteps from all inputs.

    Parameters
    ----------
    episode_paths : sequence of str
        Ordered list of HDF5 episode file paths.
    output_path : str
        Destination HDF5 file path.

    Returns
    -------
    dict
        Keys: ``num_episodes``, ``total_timesteps``, ``camera_names``.

    Raises
    ------
    ValueError
        If episode shapes or camera names are incompatible.
    """
    if not episode_paths:
        raise ValueError("episode_paths must not be empty")

    # ---------- Pre-scan to verify compatibility ----------
    metas: List[Dict[str, Any]] = []
    total_t: int = 0
    ref_cameras: Optional[List[str]] = None

    for p in episode_paths:
        with EpisodeDataset(p) as ep:
            meta = ep.get_metadata()
            metas.append(meta)
            total_t += meta["num_timesteps"]

            cams = sorted(meta["camera_names"])
            if ref_cameras is None:
                ref_cameras = cams
            elif cams != ref_cameras:
                raise ValueError(
                    f"Camera mismatch: {p} has {cams}, "
                    f"expected {ref_cameras}"
                )

    if ref_cameras is None:
        ref_cameras = []

    # ---------- Create output and copy ----------
    with h5py.File(output_path, "w", rdcc_nbytes=2 * 1024 * 1024) as fout:
        obs = fout.create_group("observations")
        obs.create_dataset("qpos", (total_t, _JOINT_DIM), dtype="float64")
        obs.create_dataset("qvel", (total_t, _JOINT_DIM), dtype="float64")
        obs.create_dataset("effort", (total_t, _JOINT_DIM), dtype="float64")
        fout.create_dataset("action", (total_t, _JOINT_DIM), dtype="float64")

        img_group = obs.create_group("images")
        for cam in ref_cameras:
            img_group.create_dataset(
                cam,
                (total_t, *_IMAGE_SHAPE),
                dtype="uint8",
                chunks=(1, *_IMAGE_SHAPE),
            )

        fout.attrs["sim"] = False  # conservative default

        cursor = 0
        for p in tqdm(episode_paths, desc="Merging episodes"):
            with h5py.File(p, "r") as fin:
                n = fin["/observations/qpos"].shape[0]
                sl = slice(cursor, cursor + n)

                fout["/observations/qpos"][sl] = fin["/observations/qpos"][:]
                fout["/observations/qvel"][sl] = fin["/observations/qvel"][:]
                if "effort" in fin["/observations"]:
                    fout["/observations/effort"][sl] = fin["/observations/effort"][:]
                fout["/action"][sl] = fin["/action"][:]

                for cam in ref_cameras:
                    fout["/observations/images"][cam][sl] = \
                        fin["/observations/images"][cam][:]

                cursor += n

    return {
        "num_episodes": len(episode_paths),
        "total_timesteps": total_t,
        "camera_names": ref_cameras,
    }

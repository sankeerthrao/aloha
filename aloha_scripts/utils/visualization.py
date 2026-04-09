"""
Enhanced visualization utilities for ALOHA.

Provides publication-quality plotting for joint trajectories, camera feeds,
episode statistics, and diagnostic dashboards.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Use non-interactive backend when no display available
if os.environ.get("DISPLAY") is None and os.environ.get("WAYLAND_DISPLAY") is None:
    matplotlib.use("Agg")


JOINT_NAMES = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
STATE_NAMES = JOINT_NAMES + ["gripper"]

# Accessible color palette
COLORS = {
    "state": "#2196F3",    # blue
    "command": "#FF5722",  # deep orange
    "error": "#F44336",    # red
    "effort": "#4CAF50",   # green
    "left": "#2196F3",     # blue
    "right": "#FF9800",    # orange
}


def plot_joint_trajectories(
    qpos: np.ndarray,
    actions: Optional[np.ndarray] = None,
    output_path: Optional[str] = None,
    title: str = "Joint Trajectories",
    labels: Tuple[str, str] = ("State", "Command"),
    figsize: Tuple[int, int] = (14, 20),
    dpi: int = 150,
) -> Optional[plt.Figure]:
    """
    Plot joint position trajectories with optional action overlay.

    Parameters
    ----------
    qpos : np.ndarray
        Joint positions, shape ``(T, 14)``.
    actions : np.ndarray, optional
        Action commands, shape ``(T, 14)``.
    output_path : str, optional
        Save to file if provided.
    title : str
        Figure title.
    labels : tuple of str
        Legend labels for state and command.
    figsize, dpi : plot dimensions.

    Returns
    -------
    plt.Figure or None
        The figure, or None if saved and closed.
    """
    num_ts, num_dim = qpos.shape
    all_names = [f"{n}_left" for n in STATE_NAMES] + [f"{n}_right" for n in STATE_NAMES]
    num_dim = min(num_dim, len(all_names))

    fig, axs = plt.subplots(num_dim, 1, figsize=figsize, dpi=dpi)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    t = np.arange(num_ts)
    for i in range(num_dim):
        ax = axs[i]
        ax.plot(t, qpos[:, i], color=COLORS["state"], alpha=0.8, linewidth=1.0, label=labels[0])
        if actions is not None:
            ax.plot(t, actions[:, i], color=COLORS["command"], alpha=0.6, linewidth=1.0,
                    linestyle="--", label=labels[1])
        ax.set_title(f"Joint {i}: {all_names[i]}", fontsize=9, pad=2)
        ax.set_ylabel("rad", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8, loc="upper right")
        if i < num_dim - 1:
            ax.set_xticklabels([])

    axs[-1].set_xlabel("Timestep", fontsize=9)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


def plot_tracking_error(
    qpos: np.ndarray,
    actions: np.ndarray,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 20),
    dpi: int = 150,
) -> Optional[plt.Figure]:
    """Plot per-joint tracking error (action - state)."""
    error = actions - qpos
    num_ts, num_dim = error.shape
    all_names = [f"{n}_left" for n in STATE_NAMES] + [f"{n}_right" for n in STATE_NAMES]
    num_dim = min(num_dim, len(all_names))

    fig, axs = plt.subplots(num_dim, 1, figsize=figsize, dpi=dpi)
    fig.suptitle("Tracking Error (Command - State)", fontsize=14, fontweight="bold")

    t = np.arange(num_ts)
    for i in range(num_dim):
        ax = axs[i]
        ax.plot(t, error[:, i], color=COLORS["error"], alpha=0.7, linewidth=0.8)
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.5)
        ax.fill_between(t, error[:, i], alpha=0.15, color=COLORS["error"])
        ax.set_title(f"Joint {i}: {all_names[i]} (MAE={np.mean(np.abs(error[:, i])):.4f})",
                      fontsize=9, pad=2)
        ax.set_ylabel("rad", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)

    axs[-1].set_xlabel("Timestep", fontsize=9)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


def plot_effort(
    effort: np.ndarray,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 20),
    dpi: int = 150,
) -> Optional[plt.Figure]:
    """Plot motor effort (torque) over time."""
    num_ts, num_dim = effort.shape
    all_names = [f"{n}_left" for n in STATE_NAMES] + [f"{n}_right" for n in STATE_NAMES]
    num_dim = min(num_dim, len(all_names))

    fig, axs = plt.subplots(num_dim, 1, figsize=figsize, dpi=dpi)
    fig.suptitle("Motor Effort", fontsize=14, fontweight="bold")

    t = np.arange(num_ts)
    for i in range(num_dim):
        ax = axs[i]
        ax.plot(t, effort[:, i], color=COLORS["effort"], alpha=0.7, linewidth=0.8)
        ax.set_title(f"Joint {i}: {all_names[i]}", fontsize=9, pad=2)
        ax.set_ylabel("effort", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)

    axs[-1].set_xlabel("Timestep", fontsize=9)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


def plot_frequency_histogram(
    dt_history: np.ndarray,
    output_path: Optional[str] = None,
    dpi: int = 150,
) -> Optional[plt.Figure]:
    """
    Plot control loop frequency distribution.

    Parameters
    ----------
    dt_history : np.ndarray
        Array of shape ``(T, 3)`` with columns [t0, t1, t2] or 1-D loop times.
    """
    if dt_history.ndim == 2 and dt_history.shape[1] >= 3:
        total_dt = dt_history[:, 2] - dt_history[:, 0]
    else:
        total_dt = dt_history

    frequencies = 1.0 / np.clip(total_dt, 1e-6, None)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=dpi)
    fig.suptitle("Control Loop Performance", fontsize=13, fontweight="bold")

    # Frequency histogram
    ax = axes[0]
    ax.hist(frequencies, bins=50, color=COLORS["state"], alpha=0.7, edgecolor="white")
    ax.axvline(np.mean(frequencies), color=COLORS["command"], linestyle="--",
               label=f"Mean: {np.mean(frequencies):.1f} Hz")
    ax.axvline(42.0, color=COLORS["error"], linestyle=":", label="Min: 42 Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Count")
    ax.set_title("Loop Frequency Distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Loop time over episode
    ax = axes[1]
    ax.plot(total_dt * 1000, color=COLORS["state"], alpha=0.7, linewidth=0.5)
    ax.axhline(np.mean(total_dt) * 1000, color=COLORS["command"], linestyle="--",
               label=f"Mean: {np.mean(total_dt)*1000:.2f} ms")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Loop Time (ms)")
    ax.set_title("Loop Time Over Episode")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


def create_episode_video(
    image_dict: Dict[str, np.ndarray],
    output_path: str,
    fps: int = 30,
    codec: str = "mp4v",
) -> None:
    """
    Create a side-by-side video from multiple camera feeds.

    Parameters
    ----------
    image_dict : dict
        Mapping camera_name -> array of shape ``(T, H, W, 3)`` (uint8, BGR).
    output_path : str
        Output video file path.
    fps : int
        Frames per second.
    codec : str
        FourCC codec string.
    """
    cam_names = sorted(image_dict.keys())
    if not cam_names:
        return

    n_frames = min(len(v) for v in image_dict.values())
    h, w = image_dict[cam_names[0]].shape[1:3]
    total_w = w * len(cam_names)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_path, fourcc, fps, (total_w, h))

    for t in range(n_frames):
        frames = []
        for cam in cam_names:
            frame = image_dict[cam][t]
            # Ensure BGR for OpenCV
            if frame.shape[2] == 3:
                frames.append(frame)
        combined = np.concatenate(frames, axis=1)
        out.write(combined)

    out.release()


def create_thumbnail_grid(
    image_dict: Dict[str, np.ndarray],
    timestep: int = 0,
    output_path: Optional[str] = None,
    dpi: int = 100,
) -> Optional[plt.Figure]:
    """
    Create a 2x2 grid of camera thumbnails at a given timestep.

    Parameters
    ----------
    image_dict : dict
        Camera name -> (T, H, W, 3) array.
    timestep : int
        Which frame to show.
    output_path : str, optional
        Save path.
    """
    cam_names = sorted(image_dict.keys())
    n_cams = len(cam_names)
    cols = min(n_cams, 2)
    rows = (n_cams + cols - 1) // cols

    fig, axs = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), dpi=dpi)
    if rows == 1 and cols == 1:
        axs = np.array([[axs]])
    elif rows == 1:
        axs = axs.reshape(1, -1)
    elif cols == 1:
        axs = axs.reshape(-1, 1)

    for idx, cam_name in enumerate(cam_names):
        r, c = divmod(idx, cols)
        ax = axs[r][c]
        frame = image_dict[cam_name][timestep]
        # Convert BGR to RGB for matplotlib
        ax.imshow(frame[:, :, ::-1])
        ax.set_title(cam_name, fontsize=10)
        ax.axis("off")

    # Hide unused subplots
    for idx in range(n_cams, rows * cols):
        r, c = divmod(idx, cols)
        axs[r][c].axis("off")

    fig.suptitle(f"Camera Views (t={timestep})", fontsize=12, fontweight="bold")
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig

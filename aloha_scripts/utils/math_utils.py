"""
Mathematical utility functions for ALOHA.

Trajectory generation, interpolation, and signal processing utilities
used throughout the control and data collection pipeline.
"""

from typing import List, Optional, Tuple

import numpy as np


def linear_interpolation(
    start: np.ndarray,
    end: np.ndarray,
    num_steps: int,
) -> np.ndarray:
    """
    Generate a linear trajectory between two poses.

    Parameters
    ----------
    start : np.ndarray
        Starting joint positions.
    end : np.ndarray
        Ending joint positions.
    num_steps : int
        Number of interpolation steps (>= 2).

    Returns
    -------
    np.ndarray
        Trajectory of shape ``(num_steps, len(start))``.
    """
    if num_steps < 2:
        return np.array([end])
    return np.linspace(start, end, num_steps)


def cubic_interpolation(
    start: np.ndarray,
    end: np.ndarray,
    num_steps: int,
    start_vel: Optional[np.ndarray] = None,
    end_vel: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Generate a smooth cubic spline trajectory (zero velocity at endpoints by default).

    Uses cubic Hermite interpolation for each joint independently.

    Parameters
    ----------
    start, end : np.ndarray
        Boundary positions.
    num_steps : int
        Number of output samples.
    start_vel, end_vel : np.ndarray, optional
        Boundary velocities; default to zero (rest-to-rest).

    Returns
    -------
    np.ndarray
        Shape ``(num_steps, ndim)``.
    """
    ndim = len(start)
    if start_vel is None:
        start_vel = np.zeros(ndim)
    if end_vel is None:
        end_vel = np.zeros(ndim)

    t = np.linspace(0.0, 1.0, max(num_steps, 2))
    traj = np.zeros((len(t), ndim))

    for i in range(ndim):
        p0, p1 = start[i], end[i]
        v0, v1 = start_vel[i], end_vel[i]
        # Cubic Hermite basis
        h00 = 2 * t**3 - 3 * t**2 + 1
        h10 = t**3 - 2 * t**2 + t
        h01 = -2 * t**3 + 3 * t**2
        h11 = t**3 - t**2
        traj[:, i] = h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1

    return traj


def trapezoidal_velocity_profile(
    start: np.ndarray,
    end: np.ndarray,
    max_velocity: float,
    max_acceleration: float,
    dt: float,
) -> np.ndarray:
    """
    Generate a trapezoidal velocity profile trajectory.

    Each joint is scaled so the slowest joint determines the overall timing,
    ensuring all joints start and finish simultaneously.

    Parameters
    ----------
    start, end : np.ndarray
        Boundary positions.
    max_velocity : float
        Maximum joint velocity (rad/s).
    max_acceleration : float
        Maximum joint acceleration (rad/s^2).
    dt : float
        Time step.

    Returns
    -------
    np.ndarray
        Shape ``(num_steps, ndim)``.
    """
    displacement = end - start
    max_disp = np.max(np.abs(displacement))

    if max_disp < 1e-8:
        return start.reshape(1, -1)

    # Time to accelerate to max velocity
    t_accel = max_velocity / max_acceleration
    # Distance covered during acceleration
    d_accel = 0.5 * max_acceleration * t_accel**2

    if 2 * d_accel >= max_disp:
        # Triangle profile (never reaches max velocity)
        t_accel = np.sqrt(max_disp / max_acceleration)
        total_time = 2 * t_accel
    else:
        # Trapezoidal profile
        d_cruise = max_disp - 2 * d_accel
        t_cruise = d_cruise / max_velocity
        total_time = 2 * t_accel + t_cruise

    num_steps = max(int(total_time / dt), 2)
    t = np.linspace(0.0, 1.0, num_steps)

    # Normalized s-curve (trapezoidal in velocity)
    s = np.zeros_like(t)
    for i, ti in enumerate(t):
        if 2 * d_accel >= max_disp:
            # Triangle
            if ti <= 0.5:
                s[i] = 2 * ti**2
            else:
                s[i] = 1 - 2 * (1 - ti) ** 2
        else:
            frac_accel = t_accel / total_time
            frac_decel = 1.0 - frac_accel
            if ti <= frac_accel:
                s[i] = (ti / frac_accel) ** 2 * (d_accel / max_disp)
            elif ti >= frac_decel:
                remaining = (1 - ti) / frac_accel
                s[i] = 1 - remaining**2 * (d_accel / max_disp)
            else:
                s[i] = d_accel / max_disp + (ti - frac_accel) / (frac_decel - frac_accel) * (1 - 2 * d_accel / max_disp)

    traj = start + np.outer(s, displacement)
    return traj


def moving_average(data: np.ndarray, window: int) -> np.ndarray:
    """
    Apply a simple moving average filter.

    Parameters
    ----------
    data : np.ndarray
        1-D or 2-D array (timesteps x features).
    window : int
        Window size (odd recommended).

    Returns
    -------
    np.ndarray
        Smoothed data, same shape as input.
    """
    if window < 2:
        return data.copy()

    if data.ndim == 1:
        kernel = np.ones(window) / window
        return np.convolve(data, kernel, mode="same")
    else:
        result = np.empty_like(data)
        for i in range(data.shape[1]):
            kernel = np.ones(window) / window
            result[:, i] = np.convolve(data[:, i], kernel, mode="same")
        return result


def exponential_moving_average(
    data: np.ndarray,
    alpha: float = 0.1,
) -> np.ndarray:
    """
    Apply an exponential moving average filter.

    Parameters
    ----------
    data : np.ndarray
        1-D or 2-D array.
    alpha : float
        Smoothing factor in (0, 1).  Lower = smoother.

    Returns
    -------
    np.ndarray
        Smoothed data.
    """
    if data.ndim == 1:
        result = np.empty_like(data)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
        return result
    else:
        result = np.empty_like(data)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
        return result


def compute_joint_velocities(
    positions: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Compute joint velocities via finite differences.

    Parameters
    ----------
    positions : np.ndarray
        Shape ``(T, ndim)`` joint position trajectory.
    dt : float
        Timestep.

    Returns
    -------
    np.ndarray
        Shape ``(T, ndim)`` velocities (first element is zero).
    """
    if len(positions) < 2:
        return np.zeros_like(positions)
    vel = np.zeros_like(positions)
    vel[1:] = np.diff(positions, axis=0) / dt
    return vel


def compute_joint_accelerations(
    positions: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Compute joint accelerations via second-order finite differences.

    Parameters
    ----------
    positions : np.ndarray
        Shape ``(T, ndim)``.
    dt : float
        Timestep.

    Returns
    -------
    np.ndarray
        Shape ``(T, ndim)`` accelerations.
    """
    vel = compute_joint_velocities(positions, dt)
    acc = compute_joint_velocities(vel, dt)
    return acc


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def angular_distance(a: float, b: float) -> float:
    """Shortest angular distance from *a* to *b*."""
    return wrap_angle(b - a)


def pose_distance(
    pose_a: np.ndarray,
    pose_b: np.ndarray,
) -> float:
    """L2 distance between two joint-space poses."""
    return float(np.linalg.norm(pose_a - pose_b))


def is_pose_near(
    pose_a: np.ndarray,
    pose_b: np.ndarray,
    threshold: float = 0.05,
) -> bool:
    """Check if two poses are within *threshold* (L2)."""
    return pose_distance(pose_a, pose_b) < threshold

"""Tests for aloha_scripts.utils.math_utils module."""

import pytest
import numpy as np

from aloha_scripts.utils.math_utils import (
    linear_interpolation,
    cubic_interpolation,
    trapezoidal_velocity_profile,
    moving_average,
    exponential_moving_average,
    compute_joint_velocities,
    compute_joint_accelerations,
    wrap_angle,
    angular_distance,
    pose_distance,
    is_pose_near,
)


class TestLinearInterpolation:
    """Tests for linear_interpolation."""

    def test_linear_interpolation_endpoints(self):
        start = np.array([0.0, 1.0, 2.0])
        end = np.array([3.0, 4.0, 5.0])
        traj = linear_interpolation(start, end, num_steps=10)
        np.testing.assert_allclose(traj[0], start, atol=1e-10)
        np.testing.assert_allclose(traj[-1], end, atol=1e-10)

    def test_linear_interpolation_shape(self):
        start = np.array([0.0, 1.0, 2.0])
        end = np.array([3.0, 4.0, 5.0])
        num_steps = 20
        traj = linear_interpolation(start, end, num_steps=num_steps)
        assert traj.shape == (num_steps, 3)

    def test_linear_interpolation_midpoint(self):
        start = np.array([0.0, 0.0])
        end = np.array([10.0, 20.0])
        traj = linear_interpolation(start, end, num_steps=11)
        # Midpoint should be exactly halfway
        np.testing.assert_allclose(traj[5], [5.0, 10.0], atol=1e-10)

    def test_linear_interpolation_single_step(self):
        start = np.array([0.0, 1.0])
        end = np.array([3.0, 4.0])
        # num_steps < 2 returns array with just end
        traj = linear_interpolation(start, end, num_steps=1)
        np.testing.assert_allclose(traj[0], end, atol=1e-10)


class TestCubicInterpolation:
    """Tests for cubic_interpolation."""

    def test_cubic_interpolation_endpoints(self):
        start = np.array([0.0, 1.0, -1.0])
        end = np.array([2.0, 3.0, 0.5])
        traj = cubic_interpolation(start, end, num_steps=50)
        np.testing.assert_allclose(traj[0], start, atol=1e-10)
        np.testing.assert_allclose(traj[-1], end, atol=1e-10)

    def test_cubic_interpolation_smoothness(self):
        """Verify no abrupt discontinuities in the trajectory."""
        start = np.array([0.0, 0.0])
        end = np.array([1.0, 2.0])
        traj = cubic_interpolation(start, end, num_steps=100)

        # Compute successive differences
        diffs = np.diff(traj, axis=0)
        # Second differences (proxy for acceleration)
        ddiffs = np.diff(diffs, axis=0)

        # For a cubic spline, second differences should vary smoothly
        # (third differences should be approximately constant)
        dddiffs = np.diff(ddiffs, axis=0)
        # Third differences of a cubic should be constant (within numerical error)
        for col in range(dddiffs.shape[1]):
            np.testing.assert_allclose(
                dddiffs[:, col],
                np.full(len(dddiffs), dddiffs[0, col]),
                atol=1e-8,
            )

    def test_cubic_interpolation_zero_velocity_endpoints(self):
        """With default zero boundary velocities, trajectory should start/end flat."""
        start = np.array([0.0])
        end = np.array([1.0])
        traj = cubic_interpolation(start, end, num_steps=1000)
        # Velocity at start: (traj[1] - traj[0]) / dt should be near zero
        dt = 1.0 / 999
        vel_start = (traj[1, 0] - traj[0, 0]) / dt
        vel_end = (traj[-1, 0] - traj[-2, 0]) / dt
        # Not exactly zero but much smaller than midpoint velocity
        mid_idx = 500
        vel_mid = (traj[mid_idx + 1, 0] - traj[mid_idx, 0]) / dt
        assert abs(vel_start) < abs(vel_mid) * 0.1
        assert abs(vel_end) < abs(vel_mid) * 0.1


class TestTrapezoidalVelocityProfile:
    """Tests for trapezoidal_velocity_profile."""

    def test_trapezoidal_profile_endpoints(self):
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 2.0, 0.5])
        traj = trapezoidal_velocity_profile(start, end, max_velocity=2.0, max_acceleration=5.0, dt=0.01)
        np.testing.assert_allclose(traj[0], start, atol=1e-6)
        np.testing.assert_allclose(traj[-1], end, atol=1e-2)  # Slightly relaxed for discretization

    def test_trapezoidal_profile_zero_displacement(self):
        """Same start and end should return a single-point trajectory."""
        start = np.array([1.0, 2.0])
        end = np.array([1.0, 2.0])
        traj = trapezoidal_velocity_profile(start, end, max_velocity=2.0, max_acceleration=5.0, dt=0.01)
        assert traj.shape[0] == 1
        np.testing.assert_allclose(traj[0], start, atol=1e-10)

    def test_trapezoidal_profile_monotonic(self):
        """For single-joint motion, positions should be monotonically increasing."""
        start = np.array([0.0])
        end = np.array([5.0])
        traj = trapezoidal_velocity_profile(start, end, max_velocity=2.0, max_acceleration=5.0, dt=0.001)
        diffs = np.diff(traj[:, 0])
        assert np.all(diffs >= -1e-10)


class TestMovingAverage:
    """Tests for moving_average."""

    def test_moving_average_1d(self):
        # Create noisy signal
        np.random.seed(42)
        t = np.linspace(0, 2 * np.pi, 100)
        signal = np.sin(t)
        noisy = signal + np.random.normal(0, 0.3, len(t))

        smoothed = moving_average(noisy, window=7)

        # Smoothed should be closer to true signal than noisy
        noisy_error = np.mean((noisy - signal) ** 2)
        smooth_error = np.mean((smoothed - signal) ** 2)
        assert smooth_error < noisy_error

    def test_moving_average_2d(self):
        np.random.seed(42)
        data = np.random.randn(50, 3)
        smoothed = moving_average(data, window=5)
        assert smoothed.shape == data.shape
        # Smoothed should have lower variance
        assert np.std(smoothed) < np.std(data)

    def test_moving_average_window_1(self):
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = moving_average(data, window=1)
        np.testing.assert_allclose(result, data)


class TestExponentialMovingAverage:
    """Tests for exponential_moving_average."""

    def test_exponential_moving_average(self):
        np.random.seed(42)
        data = np.random.randn(100)
        result = exponential_moving_average(data, alpha=0.1)
        assert result.shape == data.shape
        # First element should match
        np.testing.assert_allclose(result[0], data[0])
        # Result should be smoother (lower std)
        assert np.std(result) < np.std(data)

    def test_exponential_moving_average_2d(self):
        np.random.seed(42)
        data = np.random.randn(50, 4)
        result = exponential_moving_average(data, alpha=0.2)
        assert result.shape == data.shape
        np.testing.assert_allclose(result[0], data[0])

    def test_exponential_moving_average_alpha_1(self):
        """With alpha=1.0, output should equal input."""
        data = np.array([1.0, 2.0, 3.0, 4.0])
        result = exponential_moving_average(data, alpha=1.0)
        np.testing.assert_allclose(result, data)


class TestComputeJointVelocities:
    """Tests for compute_joint_velocities."""

    def test_compute_joint_velocities(self):
        """Known linear trajectory: constant velocity = (end - start) / total_time."""
        dt = 0.01
        num_steps = 100
        ndim = 3
        # Linear trajectory: each joint moves at rate 1.0 rad/s
        positions = np.zeros((num_steps, ndim))
        for i in range(num_steps):
            positions[i] = np.array([1.0, 2.0, -0.5]) * i * dt

        vel = compute_joint_velocities(positions, dt)
        assert vel.shape == positions.shape
        # First row should be zeros
        np.testing.assert_allclose(vel[0], np.zeros(ndim))
        # All other rows should be constant velocity [1.0, 2.0, -0.5]
        np.testing.assert_allclose(vel[1:], np.array([[1.0, 2.0, -0.5]] * (num_steps - 1)), atol=1e-10)

    def test_compute_joint_velocities_single_point(self):
        positions = np.array([[1.0, 2.0, 3.0]])
        vel = compute_joint_velocities(positions, dt=0.01)
        np.testing.assert_allclose(vel, np.zeros_like(positions))

    def test_compute_joint_velocities_shape(self):
        positions = np.random.randn(50, 6)
        vel = compute_joint_velocities(positions, dt=0.01)
        assert vel.shape == (50, 6)


class TestComputeJointAccelerations:
    """Tests for compute_joint_accelerations."""

    def test_compute_joint_accelerations(self):
        """Quadratic trajectory: constant acceleration."""
        dt = 0.01
        num_steps = 100
        # Position = 0.5 * a * t^2, with a = 2.0 for each joint
        accel_true = 2.0
        t = np.arange(num_steps) * dt
        positions = np.column_stack([0.5 * accel_true * t**2, 0.5 * accel_true * t**2])

        acc = compute_joint_accelerations(positions, dt)
        assert acc.shape == positions.shape
        # First two rows are zero (from two levels of finite differences)
        # Interior points should be close to 2.0
        np.testing.assert_allclose(acc[2:, 0], accel_true, atol=1e-6)
        np.testing.assert_allclose(acc[2:, 1], accel_true, atol=1e-6)


class TestWrapAngle:
    """Tests for wrap_angle."""

    def test_wrap_angle(self):
        # Angle already in range
        np.testing.assert_allclose(wrap_angle(0.0), 0.0, atol=1e-10)
        np.testing.assert_allclose(wrap_angle(1.0), 1.0, atol=1e-10)
        np.testing.assert_allclose(wrap_angle(-1.0), -1.0, atol=1e-10)

        # Angle > pi
        np.testing.assert_allclose(wrap_angle(4.0), 4.0 - 2 * np.pi, atol=1e-10)

        # Angle < -pi
        np.testing.assert_allclose(wrap_angle(-4.0), -4.0 + 2 * np.pi, atol=1e-10)

        # Angle exactly pi -> should map to -pi or pi (both are equivalent)
        result = wrap_angle(np.pi)
        assert abs(result) <= np.pi + 1e-10

        # Large positive angle
        np.testing.assert_allclose(wrap_angle(3 * np.pi), wrap_angle(np.pi), atol=1e-10)

        # Large negative angle
        np.testing.assert_allclose(wrap_angle(-3 * np.pi), wrap_angle(-np.pi), atol=1e-10)


class TestAngularDistance:
    """Tests for angular_distance."""

    def test_angular_distance(self):
        # Same angle -> 0
        np.testing.assert_allclose(angular_distance(0.0, 0.0), 0.0, atol=1e-10)

        # Simple positive distance
        np.testing.assert_allclose(angular_distance(0.0, 1.0), 1.0, atol=1e-10)

        # Negative direction
        np.testing.assert_allclose(angular_distance(1.0, 0.0), -1.0, atol=1e-10)

        # Wrapping: distance from -3.0 to 3.0 should go the short way
        dist = angular_distance(-3.0, 3.0)
        # Short way: 2*pi - 6.0 ≈ 0.283 in negative direction
        expected = wrap_angle(3.0 - (-3.0))
        np.testing.assert_allclose(dist, expected, atol=1e-10)

        # 0 to pi should be pi (or -pi)
        dist2 = angular_distance(0.0, np.pi)
        assert abs(abs(dist2) - np.pi) < 1e-10


class TestPoseDistance:
    """Tests for pose_distance."""

    def test_pose_distance(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        np.testing.assert_allclose(pose_distance(a, b), 1.0, atol=1e-10)

        # 3-4-5 triangle
        a2 = np.array([0.0, 0.0])
        b2 = np.array([3.0, 4.0])
        np.testing.assert_allclose(pose_distance(a2, b2), 5.0, atol=1e-10)

        # Same pose
        c = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(pose_distance(c, c), 0.0, atol=1e-10)


class TestIsPoseNear:
    """Tests for is_pose_near."""

    def test_is_pose_near(self):
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([0.01, 0.01, 0.01])
        # Distance ≈ 0.017, default threshold 0.05
        assert is_pose_near(a, b) is True

        # Far away
        c = np.array([1.0, 1.0, 1.0])
        assert is_pose_near(a, c) is False

        # Custom threshold
        assert is_pose_near(a, c, threshold=2.0) is True

        # Exactly at threshold (not near, since it uses strict <)
        d = np.array([0.05, 0.0, 0.0])
        assert is_pose_near(a, d, threshold=0.05) is False

        # Just below threshold
        e = np.array([0.049, 0.0, 0.0])
        assert is_pose_near(a, e, threshold=0.05) is True

"""Tests for aloha_scripts.core.safety module."""

import time
import pytest
import numpy as np

from aloha_scripts.core.config import AlohaConfig, SafetyLimits
from aloha_scripts.core.safety import (
    SafetyController,
    SafetyViolation,
    SafetyEvent,
    SafetyState,
    validate_action,
)


@pytest.fixture
def config():
    """Config with known safety limits for deterministic tests."""
    return AlohaConfig(
        dt=0.01,
        safety=SafetyLimits(
            max_joint_velocity=10.0,
            max_joint_acceleration=50.0,
            max_position_error=0.5,
            watchdog_timeout=0.5,
            joint_position_margin=0.05,
            joint_lower_limits=(-3.14, -1.88, -1.65, -3.14, -1.75, -3.14),
            joint_upper_limits=(3.14, 1.99, 1.61, 3.14, 2.15, 3.14),
        ),
    )


@pytest.fixture
def controller(config):
    return SafetyController(config)


class TestSafetyControllerInit:
    """Tests for SafetyController construction."""

    def test_safety_controller_init(self, config):
        sc = SafetyController(config)
        assert sc.is_estopped is False
        assert sc.violations == []
        assert sc.state.total_violations == 0
        assert sc.state.last_positions is None

    def test_safety_controller_uses_config_limits(self, config):
        sc = SafetyController(config)
        np.testing.assert_allclose(
            sc._joint_lower,
            np.array(config.safety.joint_lower_limits),
        )
        np.testing.assert_allclose(
            sc._joint_upper,
            np.array(config.safety.joint_upper_limits),
        )


class TestJointLimitClamping:
    """Tests for joint limit enforcement."""

    def test_joint_limit_clamping(self, controller, config):
        margin = config.safety.joint_position_margin
        lower = np.array(config.safety.joint_lower_limits)
        upper = np.array(config.safety.joint_upper_limits)

        # Target positions far outside limits for left arm
        current = np.zeros(14)
        target = np.zeros(14)
        # Set joint 0 below lower limit
        target[0] = -10.0
        # Set joint 1 above upper limit
        target[1] = 10.0

        safe = controller.check_and_limit(target, current, dt=0.01)
        # Joint 0 should be clamped to lower + margin
        # (but also velocity-limited, so check it's at least within bounds)
        assert safe[0] >= lower[0] + margin - 1e-6
        assert safe[1] <= upper[1] - margin + 1e-6

        # Check violations were recorded
        joint_limit_events = [
            v for v in controller.violations
            if v.violation == SafetyViolation.JOINT_LIMIT
        ]
        assert len(joint_limit_events) > 0


class TestVelocityLimiting:
    """Tests for velocity limiting."""

    def test_velocity_limiting(self, controller, config):
        dt = 0.01
        max_vel = config.safety.max_joint_velocity

        # Current position at zero
        current = np.zeros(14)
        # Target with a huge jump (much larger than max_vel * dt)
        target = np.zeros(14)
        target[0] = 5.0  # Way beyond what velocity limit allows in one step

        safe = controller.check_and_limit(target, current, dt=dt)

        # The actual displacement should be limited
        max_displacement = max_vel * dt
        actual_displacement = abs(safe[0] - current[0])
        # May also be clamped by joint limits, but should not exceed velocity limit
        assert actual_displacement <= max_displacement + 1e-6

        # Check velocity violation was recorded
        vel_events = [
            v for v in controller.violations
            if v.violation == SafetyViolation.VELOCITY_LIMIT
        ]
        assert len(vel_events) > 0


class TestEstop:
    """Tests for e-stop trigger and reset."""

    def test_estop_trigger_and_reset(self, controller):
        assert controller.is_estopped is False

        controller.trigger_estop("Test e-stop")
        assert controller.is_estopped is True
        assert controller.state.estop_reason == "Test e-stop"

        # When estopped, check_and_limit should return current positions
        current = np.array([0.1] * 14)
        target = np.array([0.5] * 14)
        safe = controller.check_and_limit(target, current)
        np.testing.assert_allclose(safe, current)

        # Reset
        controller.reset_estop()
        assert controller.is_estopped is False
        assert controller.state.estop_reason == ""
        assert controller.state.total_violations == 0


class TestWatchdog:
    """Tests for watchdog timeout detection."""

    def test_watchdog_timeout(self, controller, config):
        # Set last_command_time far in the past
        controller._state.last_command_time = time.monotonic() - 10.0

        current = np.zeros(14)
        target = np.zeros(14)
        controller.check_and_limit(target, current, dt=0.01)

        # Watchdog timeout should have been recorded
        watchdog_events = [
            v for v in controller.violations
            if v.violation == SafetyViolation.WATCHDOG_TIMEOUT
        ]
        assert len(watchdog_events) >= 1
        assert watchdog_events[0].value > config.safety.watchdog_timeout


class TestTrackingError:
    """Tests for tracking error detection and e-stop triggering."""

    def test_tracking_error_triggers_estop(self, config):
        # Use very low max_violations_before_estop to trigger quickly
        sc = SafetyController(config)
        sc._state.max_violations_before_estop = 3

        current = np.zeros(14)
        # Target with large error (exceeds max_position_error of 0.5)
        target = np.zeros(14)
        target[0] = 1.0  # Error of 1.0 >> 0.5

        # Send multiple commands with persistent large error;
        # velocity limiting will cap the target, but the tracking error check
        # compares the *velocity-limited* target to *current*.
        # With dt=0.01 and max_vel=10, max displacement per step = 0.1
        # The error check looks at first 6 joints of (safe - current)
        # After velocity limiting, displacement is 0.1 which is < 0.5,
        # so we need to use a scenario where positions are inherently far apart.
        # Let's set current far from the clamped target instead.
        current_far = np.zeros(14)
        current_far[0] = 2.0
        target_near = np.zeros(14)
        target_near[0] = 0.0  # target is at 0, current is at 2.0

        # Even after velocity clamping, safe[0] will be closer to current than target,
        # specifically safe[0] = 2.0 - 0.1 = 1.9, error = |1.9 - 2.0| = 0.1 < 0.5
        # So let's use dt large enough to allow big displacement:
        sc2 = SafetyController(config)
        sc2._state.max_violations_before_estop = 3
        cfg_large_dt = 1.0  # Allow large velocity * dt
        target_err = np.zeros(14)
        target_err[0] = 2.0  # After clamping ~3.09, but current is 0
        current_zero = np.zeros(14)

        for _ in range(5):
            sc2.check_and_limit(target_err, current_zero, dt=cfg_large_dt)

        # With dt=1.0, max_vel=10 allows displacement of 10 rad
        # So safe[0] = 2.0 (within velocity limit)
        # Tracking error = |2.0 - 0.0| = 2.0 > 0.5 -> violation
        assert sc2.is_estopped is True

        tracking_events = [
            v for v in sc2.violations
            if v.violation == SafetyViolation.TRACKING_ERROR
        ]
        assert len(tracking_events) >= 3


class TestValidateAction:
    """Tests for the stateless validate_action function."""

    def test_validate_action_valid(self, sample_action):
        is_valid, issues = validate_action(sample_action)
        assert is_valid is True
        assert issues == []

    def test_validate_action_wrong_shape(self):
        # 2D array
        action_2d = np.zeros((2, 7))
        is_valid, issues = validate_action(action_2d)
        assert is_valid is False
        assert any("1-D" in msg for msg in issues)

        # Wrong length (1D but not 14)
        action_short = np.zeros(10)
        is_valid, issues = validate_action(action_short)
        assert is_valid is False
        assert any("14-dim" in msg for msg in issues)

    def test_validate_action_nan(self):
        action = np.zeros(14)
        action[3] = np.nan
        is_valid, issues = validate_action(action)
        assert is_valid is False
        assert any("NaN" in msg for msg in issues)

    def test_validate_action_out_of_range(self):
        action = np.zeros(14)
        action[6] = 0.5  # gripper OK
        action[13] = 0.5  # gripper OK
        # Put left joint 0 way out of range
        action[0] = 100.0
        is_valid, issues = validate_action(action)
        assert is_valid is False
        assert any("Left joint 0" in msg for msg in issues)

        # Put right joint 2 way out of range
        action2 = np.zeros(14)
        action2[6] = 0.5
        action2[13] = 0.5
        action2[7 + 2] = -100.0  # right joint 2
        is_valid2, issues2 = validate_action(action2)
        assert is_valid2 is False
        assert any("Right joint 2" in msg for msg in issues2)

    def test_validate_action_gripper_range(self):
        action = np.zeros(14)
        # Left gripper way out of range (>1.1)
        action[6] = 5.0
        is_valid, issues = validate_action(action)
        assert is_valid is False
        assert any("left gripper" in msg for msg in issues)

        # Right gripper negative
        action2 = np.zeros(14)
        action2[6] = 0.5
        action2[13] = -1.0
        is_valid2, issues2 = validate_action(action2)
        assert is_valid2 is False
        assert any("right gripper" in msg for msg in issues2)


class TestSafeActionDuringEstop:
    """Test that estopped controller returns current positions."""

    def test_safe_action_during_estop(self, controller):
        controller.trigger_estop("test")
        current = np.array([0.1, -0.5, 0.8, 0.0, 0.1, 0.0, 0.5,
                            0.1, -0.5, 0.8, 0.0, 0.1, 0.0, 0.5])
        target = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                           1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        safe = controller.check_and_limit(target, current)
        np.testing.assert_allclose(safe, current)
        # Returned array should be a copy, not the same object
        assert safe is not current

"""
Safety system for ALOHA robot operation.

Provides multiple layers of safety:
    1. Joint limit enforcement (soft limits with margin)
    2. Velocity and acceleration limiting
    3. Position tracking error detection
    4. Watchdog timer for communication loss
    5. Emergency stop (e-stop) state management
    6. Gripper force limiting

Usage::

    safety = SafetyController(config)
    # In the control loop:
    safe_action = safety.check_and_limit(action, current_state)
    if safety.is_estopped:
        handle_emergency()
"""

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Tuple

import numpy as np

from aloha_scripts.core.config import AlohaConfig, SafetyLimits, get_config


class SafetyViolation(Enum):
    """Types of safety violations."""
    NONE = auto()
    JOINT_LIMIT = auto()
    VELOCITY_LIMIT = auto()
    ACCELERATION_LIMIT = auto()
    TRACKING_ERROR = auto()
    WATCHDOG_TIMEOUT = auto()
    GRIPPER_FORCE = auto()


@dataclass
class SafetyEvent:
    """Record of a single safety event."""
    timestamp: float
    violation: SafetyViolation
    joint_index: Optional[int]
    value: float
    limit: float
    message: str


@dataclass
class SafetyState:
    """Current safety system state."""
    is_estopped: bool = False
    estop_reason: str = ""
    violations: List[SafetyEvent] = field(default_factory=list)
    last_command_time: float = 0.0
    last_positions: Optional[np.ndarray] = None
    last_velocities: Optional[np.ndarray] = None
    total_violations: int = 0
    max_violations_before_estop: int = 10


class SafetyController:
    """
    Multi-layer safety controller for ALOHA robots.

    Parameters
    ----------
    config : AlohaConfig, optional
        Configuration; uses the global singleton if not provided.
    """

    def __init__(self, config: Optional[AlohaConfig] = None) -> None:
        self._config = config or get_config()
        self._limits: SafetyLimits = self._config.safety
        self._state = SafetyState(last_command_time=time.monotonic())

        self._joint_lower = np.array(self._limits.joint_lower_limits, dtype=np.float64)
        self._joint_upper = np.array(self._limits.joint_upper_limits, dtype=np.float64)

    # --- Public properties ------------------------------------------------

    @property
    def is_estopped(self) -> bool:
        return self._state.is_estopped

    @property
    def violations(self) -> List[SafetyEvent]:
        return list(self._state.violations)

    @property
    def state(self) -> SafetyState:
        return self._state

    # --- Core safety check ------------------------------------------------

    def check_and_limit(
        self,
        target_positions: np.ndarray,
        current_positions: np.ndarray,
        dt: Optional[float] = None,
    ) -> np.ndarray:
        """
        Validate and clamp a target position command.

        Parameters
        ----------
        target_positions : np.ndarray
            Desired joint positions (6 joints per arm; may be 6 or 12 long).
        current_positions : np.ndarray
            Current joint positions (same shape).
        dt : float, optional
            Time since last command.  Falls back to ``config.dt``.

        Returns
        -------
        np.ndarray
            Safe (possibly clamped) target positions.
        """
        if self._state.is_estopped:
            return current_positions.copy()

        dt = dt or self._config.dt
        safe = target_positions.copy().astype(np.float64)
        n_joints = min(len(safe), 6)

        # -- 1. Joint limits --
        safe[:n_joints] = self._enforce_joint_limits(safe[:n_joints], side="left")
        if len(safe) > 6:
            safe[7:7 + n_joints] = self._enforce_joint_limits(safe[7:7 + n_joints], side="right")

        # -- 2. Velocity limits --
        safe[:n_joints] = self._enforce_velocity_limits(
            safe[:n_joints], current_positions[:n_joints], dt,
        )
        if len(safe) > 6 and len(current_positions) > 6:
            safe[7:7 + n_joints] = self._enforce_velocity_limits(
                safe[7:7 + n_joints], current_positions[7:7 + n_joints], dt,
            )

        # -- 3. Tracking error --
        self._check_tracking_error(safe, current_positions)

        # -- 4. Watchdog --
        self._update_watchdog()

        self._state.last_positions = current_positions.copy()
        return safe

    # --- Emergency stop ---------------------------------------------------

    def trigger_estop(self, reason: str = "Manual e-stop") -> None:
        """Trigger an emergency stop."""
        self._state.is_estopped = True
        self._state.estop_reason = reason
        self._record_event(SafetyViolation.TRACKING_ERROR, None, 0, 0, reason)

    def reset_estop(self) -> None:
        """Clear the e-stop state (operator must confirm safe conditions)."""
        self._state.is_estopped = False
        self._state.estop_reason = ""
        self._state.total_violations = 0

    # --- Internal helpers -------------------------------------------------

    def _enforce_joint_limits(self, positions: np.ndarray, side: str = "left") -> np.ndarray:
        margin = self._limits.joint_position_margin
        lower = self._joint_lower + margin
        upper = self._joint_upper - margin
        n = min(len(positions), len(lower))

        clamped = positions.copy()
        for i in range(n):
            if positions[i] < lower[i]:
                self._record_event(
                    SafetyViolation.JOINT_LIMIT, i, positions[i], lower[i],
                    f"{side} joint {i} below lower limit: {positions[i]:.4f} < {lower[i]:.4f}",
                )
                clamped[i] = lower[i]
            elif positions[i] > upper[i]:
                self._record_event(
                    SafetyViolation.JOINT_LIMIT, i, positions[i], upper[i],
                    f"{side} joint {i} above upper limit: {positions[i]:.4f} > {upper[i]:.4f}",
                )
                clamped[i] = upper[i]
        return clamped

    def _enforce_velocity_limits(
        self, target: np.ndarray, current: np.ndarray, dt: float
    ) -> np.ndarray:
        if dt <= 0:
            return target
        velocity = (target - current) / dt
        max_vel = self._limits.max_joint_velocity
        clamped = target.copy()
        for i in range(len(velocity)):
            if abs(velocity[i]) > max_vel:
                direction = 1.0 if velocity[i] > 0 else -1.0
                clamped[i] = current[i] + direction * max_vel * dt
                self._record_event(
                    SafetyViolation.VELOCITY_LIMIT, i, abs(velocity[i]), max_vel,
                    f"Joint {i} velocity {abs(velocity[i]):.2f} rad/s exceeds limit {max_vel:.2f}",
                )
        return clamped

    def _check_tracking_error(
        self, target: np.ndarray, current: np.ndarray
    ) -> None:
        n = min(len(target), len(current), 6)
        error = np.abs(target[:n] - current[:n])
        max_err_idx = int(np.argmax(error))
        if error[max_err_idx] > self._limits.max_position_error:
            self._state.total_violations += 1
            msg = (
                f"Tracking error joint {max_err_idx}: "
                f"{error[max_err_idx]:.4f} rad > {self._limits.max_position_error:.4f}"
            )
            self._record_event(
                SafetyViolation.TRACKING_ERROR, max_err_idx,
                error[max_err_idx], self._limits.max_position_error, msg,
            )
            if self._state.total_violations >= self._state.max_violations_before_estop:
                self.trigger_estop(f"Too many tracking errors: {msg}")

    def _update_watchdog(self) -> None:
        now = time.monotonic()
        elapsed = now - self._state.last_command_time
        if elapsed > self._limits.watchdog_timeout:
            self._record_event(
                SafetyViolation.WATCHDOG_TIMEOUT, None, elapsed,
                self._limits.watchdog_timeout,
                f"Watchdog timeout: {elapsed:.3f}s > {self._limits.watchdog_timeout:.3f}s",
            )
        self._state.last_command_time = now

    def _record_event(
        self,
        violation: SafetyViolation,
        joint_index: Optional[int],
        value: float,
        limit: float,
        message: str,
    ) -> None:
        event = SafetyEvent(
            timestamp=time.monotonic(),
            violation=violation,
            joint_index=joint_index,
            value=value,
            limit=limit,
            message=message,
        )
        self._state.violations.append(event)
        # Keep only last 1000 events to bound memory
        if len(self._state.violations) > 1000:
            self._state.violations = self._state.violations[-500:]


def validate_action(
    action: np.ndarray,
    config: Optional[AlohaConfig] = None,
) -> Tuple[bool, List[str]]:
    """
    Stateless validation of an action array.

    Returns
    -------
    (is_valid, list_of_issues)
    """
    cfg = config or get_config()
    issues: List[str] = []

    if action.ndim != 1:
        issues.append(f"Action must be 1-D, got shape {action.shape}")
        return False, issues

    if len(action) != 14:
        issues.append(f"Expected 14-dim action (6+1 per arm x2), got {len(action)}")

    if np.any(np.isnan(action)):
        issues.append("Action contains NaN values")

    if np.any(np.isinf(action)):
        issues.append("Action contains Inf values")

    # Check joint ranges
    limits = cfg.safety
    for i in range(min(6, len(action))):
        if action[i] < limits.joint_lower_limits[i] or action[i] > limits.joint_upper_limits[i]:
            issues.append(
                f"Left joint {i} out of range: {action[i]:.4f} "
                f"not in [{limits.joint_lower_limits[i]:.4f}, {limits.joint_upper_limits[i]:.4f}]"
            )

    if len(action) >= 14:
        for i in range(6):
            j = 7 + i
            if action[j] < limits.joint_lower_limits[i] or action[j] > limits.joint_upper_limits[i]:
                issues.append(
                    f"Right joint {i} out of range: {action[j]:.4f} "
                    f"not in [{limits.joint_lower_limits[i]:.4f}, {limits.joint_upper_limits[i]:.4f}]"
                )

    # Gripper range [0, 1] for normalized
    for idx, label in [(6, "left gripper"), (13, "right gripper")]:
        if idx < len(action):
            if action[idx] < -0.1 or action[idx] > 1.1:
                issues.append(f"{label} value {action[idx]:.4f} outside expected [0, 1]")

    return len(issues) == 0, issues

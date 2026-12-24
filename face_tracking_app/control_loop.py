"""The control loop: 50 times a second, where to look, and the only place that drives the robot.

Read, decide, write, like ros2_control:
1. read where the head is, measured by its motors, for the vision thread;
2. decide where to look, from what the tracker knows (aim.py);
3. write the pose (motion.py) with set_target(), the SDK's way for a control loop.

Ported from Reachy Alive v1.4.0 (control/robot_controller.py).
"""

import logging
import threading
import time

from reachy_mini import ReachyMini

from face_tracking_app.aim import FaceFollower
from face_tracking_app.motion import Motion, RobotCommand
from face_tracking_app.tracker import TrackingFacts
from face_tracking_app.tracking.place import PoseHistory

logger = logging.getLogger(__name__)


class ControlLoop:
    """Runs the control loop: one tick every TICK_S. A late tick skips the ticks it missed."""

    TICK_HZ = 50.0
    TICK_S = 1.0 / TICK_HZ
    SETTLE_AFTER_WAKE_UP_S = 0.5

    def __init__(
        self,
        follower: FaceFollower,
        motion: Motion,
        facts: TrackingFacts,
        poses: PoseHistory,
    ) -> None:
        """Keep who decides where to look, who turns the head, and what is shared with vision."""
        self._follower = follower
        self._motion = motion
        self._facts = facts
        self._poses = poses
        self.last_command: RobotCommand | None = None

    def run(
        self, reachy_mini: ReachyMini, stop_event: threading.Event, ready: threading.Event
    ) -> None:
        """Wake the robot, then run the loop until stop_event is set; put it to sleep after.

        Args:
            reachy_mini: Connected robot instance.
            stop_event: Set by the SDK to stop the app.
            ready: Set once the robot is awake, so the vision thread may start.
        """
        # enable_motors() pins the targets to the present pose, so the head
        # doesn't jump; wake_up() then brings it smoothly to neutral: set_target
        # doesn't interpolate, so streaming from the sleep pose would ask for a jump.
        reachy_mini.enable_motors()
        reachy_mini.wake_up()
        # The head still rings just after a move: images taken then would be
        # blurred and placed wrong (Reachy Alive waits SETTLE_AFTER_MOVE_S).
        stop_event.wait(self.SETTLE_AFTER_WAKE_UP_S)
        ready.set()
        try:
            tick_due_at = time.monotonic()
            while not stop_event.is_set():
                self.tick(reachy_mini, time.monotonic())
                tick_due_at = self._wait_for_next_tick(tick_due_at + self.TICK_S, stop_event)
        finally:
            try:
                reachy_mini.goto_sleep()
                reachy_mini.disable_motors()
            except Exception:
                # The connection may be gone: one line, so the error that
                # stopped the loop stays the last printed.
                logger.warning("Could not put the robot to sleep", exc_info=True)

    def tick(self, reachy_mini: ReachyMini, now: float) -> RobotCommand:
        """Run one tick at now: read, decide, write. Return the command sent."""
        # Step 1 - Read
        self._poses.record(now, reachy_mini.get_current_head_pose())

        # Step 2 - Decide
        look_at = self._follower.tick(
            self._facts.snapshot(), self._motion.body_yaw_world_rad_at(now), now
        )

        # Step 3 - Write
        command = self._motion.tick(now, look_at)
        reachy_mini.set_target(
            head=command.T_world_head,
            antennas=command.antennas_rad,
            body_yaw=command.body_yaw_world_rad,
        )
        self.last_command = command
        return command

    def _wait_for_next_tick(self, due_at: float, stop_event: threading.Event) -> float:
        """Sleep until the next tick is due, and return when it was due."""
        now = time.monotonic()
        if now < due_at:
            stop_event.wait(due_at - now)
            return due_at
        late_s = now - due_at
        skipped_ticks = int(late_s // self.TICK_S)
        if skipped_ticks:
            logger.warning("Skipped %d ticks (%.0f ms late)", skipped_ticks, late_s * 1000)
        return due_at + skipped_ticks * self.TICK_S

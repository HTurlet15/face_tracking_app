"""The control loop: 50 times a second, where to look, and the only place that drives the robot.

Read, decide, write, like ros2_control:
1. read where the head is, measured by its motors, for the vision thread;
2. decide where to look, from what the tracker knows: look at a face that
   appears, follow it, and come back over the body once it is lost
   (tracking/move.py, HeadAim);
3. write the pose (tracking/move.py, Motion) with set_target(), the SDK's way
   for a control loop.

The robot follows a face for as long as it is in view: Reachy Alive's face
following, without its attention.

Ported from Reachy Alive v1.4.0 (control/robot_controller.py).
"""

import logging
import threading
import time

import numpy as np
from reachy_mini import ReachyMini

from face_tracking_app.settings import SettingsStore
from face_tracking_app.tracker import TrackingFacts, TrackingSnapshot
from face_tracking_app.tracking.move import HeadAim, LookAt, Motion, RobotCommand
from face_tracking_app.tracking.place import PoseHistory

logger = logging.getLogger(__name__)


class ControlLoop:
    """Runs the control loop: one tick every TICK_S. A late tick skips the ticks it missed."""

    TICK_HZ = 50.0
    TICK_S = 1.0 / TICK_HZ
    SETTLE_AFTER_WAKE_UP_S = 0.5

    def __init__(self, settings: SettingsStore, facts: TrackingFacts, poses: PoseHistory) -> None:
        """Keep the tuning, and what is shared with the vision thread."""
        self._settings = settings
        self._facts = facts
        self._poses = poses
        self._aim = HeadAim()
        self._motion = Motion()
        # The appearance it last reacted to; None before the first face.
        self._following_appearance_at: float | None = None
        self._is_following = False
        self.last_command: RobotCommand | None = None

    @property
    def is_following(self) -> bool:
        """Return whether it is following a face."""
        return self._is_following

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
        self._tune()
        look_at = self.decide(self._facts.snapshot(), self._motion.body_yaw_world_rad_at(now), now)

        # Step 3 - Write
        command = self._motion.tick(now, look_at)
        reachy_mini.set_target(
            head=command.T_world_head,
            antennas=command.antennas_rad,
            body_yaw=command.body_yaw_world_rad,
        )
        self.last_command = command
        return command

    def decide(
        self, tracking: TrackingSnapshot, body_yaw_world_rad: float, now: float
    ) -> LookAt | None:
        """Return this tick's order, if any: look at a new face, follow it, or let go.

        - Case 1 - Start: a new face appeared; the head turns toward it.
        - Case 2 - Let go: the face followed is lost; the head comes back over the body.
        - Case 3 - Follow: the face is still in view; re-aim only if it moved.
        """
        # Case 1 - Start
        if (
            tracking.is_face_in_view
            and tracking.last_face_appeared_at != self._following_appearance_at
        ):
            self._following_appearance_at = tracking.last_face_appeared_at
            self._is_following = True
            look_at = self._aim.start(tracking.last_face_track)
            logger.info(
                "Face in view: looking at yaw %.0f°, pitch %.0f° (left and down positive)",
                np.degrees(look_at.yaw_world_rad),
                np.degrees(look_at.pitch_world_rad),
            )
            return look_at

        # Case 2 - Let go
        if self._is_following and not tracking.is_face_in_view:
            self._is_following = False
            logger.info("Face lost: back over the body")
            return self._aim.back_over_body(body_yaw_world_rad)

        # Case 3 - Follow
        if not self._is_following:
            return None
        return self._aim.follow(tracking.last_face_track, tracking.last_image_at, now)

    def _tune(self) -> None:
        """Hand the current settings to the aim and the motion: the page can change them."""
        settings = self._settings.get()
        self._aim.look_below_face_deg = settings.look_below_face_deg
        self._aim.min_move_to_follow_deg = settings.min_move_to_follow_deg
        self._aim.turn_duration_s = settings.turn_duration_s
        self._aim.follow_turn_duration_s = settings.follow_turn_duration_s
        self._aim.coast_after_s = settings.coast_after_s
        self._aim.coast_s = settings.coast_s
        self._aim.coast_max_deg = settings.coast_max_deg
        self._motion.body_follows_beyond_deg = settings.body_follows_beyond_deg
        self._motion.body_slower_than_head = settings.body_slower_than_head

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

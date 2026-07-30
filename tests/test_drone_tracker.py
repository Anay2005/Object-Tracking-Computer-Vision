"""Unit tests for the parts of the drone tracker that do not need Webots or YOLO.

Run with:
    PYTHONPATH=src python -m unittest discover -s tests -v"""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import drone_tracker as dt
from geometry import (
    depth_in_box,
    lens_from_camera,
    pitch_matrix,
    pixel_to_world,
    quat_to_matrix,
    world_to_pixel,
    wrap_angle,
    yaw_from_matrix,
)


# Shared helper functions for the tests.

def make_reading(pos=(0.0, 0.0, 20.0), yaw=0.0, roll=0.0, pitch=0.0,
                 rates=(0.0, 0.0, 0.0), time_s=1.0, depth_m=5.0):
    """Create a simple sensor reading for a test."""
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    body_to_world = np.array([[cos_yaw, -sin_yaw, 0.0],
                              [sin_yaw, cos_yaw, 0.0],
                              [0.0, 0.0, 1.0]])
    return dt.Reading(
        frame_bgr=np.zeros((4, 4, 3), np.uint8),
        depth_m=np.full((4, 4), depth_m, np.float32),
        pos_world_m=np.array(pos, dtype=float),
        body_to_world=body_to_world,
        yaw_rad=yaw,
        roll_rad=roll,
        pitch_rad=pitch,
        turn_rates=np.array(rates, dtype=float),
        time_s=time_s)


def make_plan(goto=(0.0, 0.0, 20.0), face_rad=0.0, camera_down_rad=0.0,
              lead=(0.0, 0.0, 0.0)):
    """Create a simple flight plan for a test."""
    return dt.Plan(goto_world_m=np.array(goto, dtype=float),
                   face_rad=face_rad,
                   camera_down_rad=camera_down_rad,
                   lead_speed_mps=np.array(lead, dtype=float))


def make_command(motors=(74.0, 74.0, 74.0, 74.0), camera_down_rad=0.3):
    """Create a simple motor command for a test."""
    return dt.Command(motors=np.array(motors, dtype=float),
                      camera_down_rad=camera_down_rad,
                      want_speed_mps=np.zeros(3),
                      want_tilt_rad=(0.0, 0.0),
                      error_m=np.zeros(3))


class FakeBox:
    """Small stand-in for a YOLO detection box."""

    def __init__(self, conf, centre_x_px, centre_y_px, width_px=30.0,
                 height_px=20.0):
        self.conf = conf
        half_w, half_h = width_px / 2.0, height_px / 2.0
        self.xyxy = [np.array([centre_x_px - half_w, centre_y_px - half_h,
                               centre_x_px + half_w, centre_y_px + half_h],
                              dtype=float)]


class TestImportContract(unittest.TestCase):
    """Tests the import contract."""

    def test_module_imports_without_webots_or_yolo(self):
        """Check that module imports without webots or yolo."""
        self.assertIn(dt.HAVE_WEBOTS, (True, False))
        self.assertIn(dt.HAVE_YOLO, (True, False))
        self.assertTrue(hasattr(dt, "TargetFilter"))
        self.assertTrue(hasattr(dt, "Safety"))


class TestGate(unittest.TestCase):
    """Tests the gate."""

    def setUp(self):
        # Camera values used by the gate tests.
        self.eyes = SimpleNamespace(lens=(400.0, 400.0, 200.0, 120.0),
                                    size=(400, 240))
        self.reading = make_reading(pos=(0.0, 0.0, 20.0))
        self.guess_world = np.array([10.0, 0.0, 0.5])
        # The predicted car is at the image centre.
        self.spot = (200.0, 120.0)
        # This box is close to the prediction.
        self.near_box = FakeBox(conf=0.20, centre_x_px=205, centre_y_px=122)
        # This box is far away but has higher confidence.
        self.far_box = FakeBox(conf=0.90, centre_x_px=380, centre_y_px=40)

    def pick(self, boxes, doubt_m):
        with patch.object(dt, "world_to_pixel", return_value=self.spot):
            return dt.Perception._pick(self.eyes, boxes, self.reading,
                                       0.0, self.guess_world, doubt_m)

    def test_most_confident_wins_before_anything_is_known(self):
        """Check that most confident wins before anything is known."""
        chosen = dt.Perception._pick(self.eyes, [self.near_box, self.far_box],
                                     self.reading, 0.0, None, 0.0)
        self.assertIs(chosen, self.far_box)

    def test_nearest_the_prediction_beats_the_most_confident(self):
        """Check that nearest the prediction beats the most confident."""
        self.assertIs(self.pick([self.near_box, self.far_box], 1.0),
                      self.near_box)

    def test_a_lone_distant_box_is_refused_rather_than_accepted(self):
        """Check that a lone distant box is refused rather than accepted."""
        self.assertIsNone(self.pick([self.far_box], 1.0))

    def test_the_gate_widens_when_the_filter_is_unsure(self):
        """Check that the gate widens when the filter is unsure."""
        self.assertIs(self.pick([self.far_box], 60.0), self.far_box)


class TestFilter(unittest.TestCase):
    """Tests the filter."""

    def test_starts_where_it_was_first_told(self):
        """Check that starts where it was first told."""
        first = np.array([5.0, -3.0, 0.5])
        filt = dt.TargetFilter(first)
        np.testing.assert_allclose(filt.pos, first)
        np.testing.assert_allclose(filt.speed, np.zeros(3))

    def test_predict_carries_position_forward_at_the_believed_speed(self):
        """Check that predict carries position forward at the believed speed."""
        filt = dt.TargetFilter(np.zeros(3))
        filt.guess[3:] = np.array([2.0, 0.0, 0.0])
        filt.predict(1.0)
        np.testing.assert_allclose(filt.pos, np.array([2.0, 0.0, 0.0]),
                                   atol=1e-9)

    def test_doubt_grows_while_coasting_and_shrinks_on_a_measurement(self):
        """Check that doubt grows while coasting and shrinks on a measurement."""
        filt = dt.TargetFilter(np.zeros(3))
        at_birth = filt.doubt
        filt.predict(0.1)
        after_coasting = filt.doubt
        self.assertGreater(after_coasting, at_birth)
        filt.update(np.array([0.2, 0.0, 0.0]))
        self.assertLess(filt.doubt, after_coasting)

    def test_ignores_a_wild_jump(self):
        """Check that ignores a wild jump."""
        filt = dt.TargetFilter(np.zeros(3))
        self.assertTrue(filt.update(np.array([1.0, 0.0, 0.0])))
        wild = np.array([dt.JUMP_LIMIT_M * 5.0, 0.0, 0.0])
        self.assertFalse(filt.update(wild))
        # A rejected measurement must not change the estimate.
        self.assertLess(float(np.linalg.norm(filt.pos)), 2.0)

    def test_speed_is_learned_from_a_run_of_positions(self):
        """Check that speed is learned from a run of positions."""
        filt = dt.TargetFilter(np.zeros(3))
        truth = np.zeros(3)
        true_speed = np.array([3.0, 0.0, 0.0])
        step_s = 0.05
        for _ in range(60):
            truth = truth + true_speed * step_s
            filt.predict(step_s)
            filt.update(truth)
        np.testing.assert_allclose(filt.speed, true_speed, atol=0.5)
        self.assertLess(float(np.linalg.norm(filt.pos - truth)), 0.5)


class TestModes(unittest.TestCase):
    """Tests the modes."""

    def setUp(self):
        self.modes = dt.StateChooser()

    def test_waits_in_starting_until_something_is_being_tracked(self):
        """Check that waits in starting until something is being tracked."""
        state = self.modes.choose(now_s=0.0, have_thing=False, saw_it=False,
                                  misses=0)
        self.assertIs(state, dt.State.STARTING)
        self.assertEqual(self.modes.reason, "just switched on")

    def test_a_good_picture_always_returns_to_following(self):
        """Check that a good picture always returns to following."""
        self.modes.state = dt.State.SEARCHING
        state = self.modes.choose(now_s=9.0, have_thing=True, saw_it=True,
                                  misses=0)
        self.assertIs(state, dt.State.FOLLOWING)

    def test_a_run_of_bad_frames_moves_from_following_to_guessing(self):
        """Check that a run of bad frames moves from following to guessing."""
        self.modes.choose(1.0, have_thing=True, saw_it=True, misses=0)
        for miss in range(dt.MISS_LIMIT):
            state = self.modes.choose(2.0, have_thing=True, saw_it=False,
                                      misses=miss + 1)
        self.assertIs(state, dt.State.GUESSING_NEXT_POS)
        self.assertEqual(self.modes.reason, "thing is hidden")

    def test_guessing_gives_up_and_starts_searching(self):
        """Check that guessing gives up and starts searching."""
        entered_s = 2.0
        self.modes.choose(1.0, True, True, 0)
        for miss in range(dt.MISS_LIMIT):
            self.modes.choose(entered_s, True, False, miss + 1)
        still_fresh = self.modes.choose(entered_s + dt.GUESS_SECONDS - 0.1,
                                        True, False, 9)
        self.assertIs(still_fresh, dt.State.GUESSING_NEXT_POS)
        gone_stale = self.modes.choose(entered_s + dt.GUESS_SECONDS + 0.1,
                                       True, False, 9)
        self.assertIs(gone_stale, dt.State.SEARCHING)
        self.assertEqual(self.modes.reason, "guess has gone stale")

    def test_searching_eventually_goes_home(self):
        """Check that searching eventually goes home."""
        self.modes.state = dt.State.SEARCHING
        self.modes.since_s = 0.0
        state = self.modes.choose(dt.SEARCH_SECONDS + 0.1, True, False, 9)
        self.assertIs(state, dt.State.GOING_HOME)
        self.assertEqual(self.modes.reason, "looking took too long")


class TestPlan(unittest.TestCase):
    """Tests the plan."""

    def setUp(self):
        self.planner = dt.Planner(home_world_m=[0.0, 0.0, 0.0])
        self.filter = dt.TargetFilter([10.0, 0.0, 0.5])
        self.drone = np.array([30.0, 0.0, 20.0])

    def test_the_goal_sits_the_requested_distance_behind_and_above(self):
        """Check that the goal sits the requested distance behind and above."""
        plan = self.planner.make(dt.State.FOLLOWING, self.drone, self.filter,
                                 dt=0.032, yaw_now_rad=0.0)
        flat_back = float(np.linalg.norm(plan.goto_world_m[:2]
                                        - self.filter.pos[:2]))
        height_up = float(plan.goto_world_m[2] - self.filter.pos[2])
        self.assertAlmostEqual(flat_back, dt.FOLLOW_BACK_M, places=6)
        self.assertAlmostEqual(height_up, dt.FOLLOW_UP_M, places=6)

    def test_the_goal_stays_on_the_line_from_the_car_to_the_drone(self):
        """Check that the goal stays on the line from the car to the drone."""
        plan = self.planner.make(dt.State.FOLLOWING, self.drone, self.filter,
                                 dt=0.032, yaw_now_rad=0.0)
        toward_drone = self.drone[:2] - self.filter.pos[:2]
        toward_goal = plan.goto_world_m[:2] - self.filter.pos[:2]
        toward_drone = toward_drone / np.linalg.norm(toward_drone)
        toward_goal = toward_goal / np.linalg.norm(toward_goal)
        np.testing.assert_allclose(toward_goal, toward_drone, atol=1e-9)

    def test_the_nose_points_at_the_car(self):
        """Check that the nose points at the car."""
        plan = self.planner.make(dt.State.FOLLOWING, self.drone, self.filter,
                                 dt=0.032, yaw_now_rad=0.0)
        wanted = math.atan2(self.filter.pos[1] - self.drone[1],
                            self.filter.pos[0] - self.drone[0])
        self.assertAlmostEqual(wrap_angle(plan.face_rad - wanted), 0.0,
                               places=9)

    def test_the_gimbal_angle_is_the_angle_down_to_the_car(self):
        """Check that the gimbal angle is the angle down to the car."""
        angle = dt.Planner._camera_down(np.array([0.0, 0.0, 10.0]),
                                        np.array([10.0, 0.0, 0.0]))
        self.assertAlmostEqual(angle, math.pi / 4.0, places=9)

    def test_searching_widens_the_ring_as_time_passes(self):
        """Check that searching widens the ring as time passes."""
        before = self.planner.ring_angle_rad
        self.planner.make(dt.State.SEARCHING, self.drone, self.filter,
                          dt=0.5, yaw_now_rad=0.0)
        self.assertGreater(self.planner.ring_angle_rad, before)

    def test_going_home_aims_at_home_and_holds_the_heading(self):
        """Check that going home aims at home and holds the heading."""
        held_yaw = 1.234
        plan = self.planner.make(dt.State.GOING_HOME, self.drone, self.filter,
                                 dt=0.032, yaw_now_rad=held_yaw)
        np.testing.assert_allclose(plan.goto_world_m[:2],
                                   self.planner.home[:2], atol=1e-9)
        self.assertAlmostEqual(plan.face_rad, held_yaw)
        self.assertAlmostEqual(plan.camera_down_rad, 0.0)

    def test_starting_climbs_without_drifting_sideways(self):
        """Check that starting climbs without drifting sideways."""
        plan = self.planner.make(dt.State.STARTING, self.drone,
                                 thing_filter=None, dt=0.032,
                                 yaw_now_rad=0.0)
        np.testing.assert_allclose(plan.goto_world_m[:2], self.drone[:2],
                                   atol=1e-9)
        self.assertGreater(plan.goto_world_m[2], 0.0)


class TestPid(unittest.TestCase):
    """Tests the pid."""

    def test_the_proportional_term_follows_the_error(self):
        """Check that the proportional term follows the error."""
        pid = dt.Pid(gain_p=1.0, gain_i=0.0, gain_d=0.0, limit=100.0)
        self.assertAlmostEqual(pid.step(2.0, measure=0.0, dt=0.1), 2.0)
        self.assertAlmostEqual(pid.step(-4.0, measure=0.0, dt=0.1), -4.0)

    def test_the_summed_term_stops_growing_at_its_own_limit(self):
        """Check that the summed term stops growing at its own limit."""
        pid = dt.Pid(gain_p=0.0, gain_i=1.0, gain_d=0.0, limit=100.0,
                     sum_limit=2.0)
        for _ in range(50):
            pid.step(10.0, measure=0.0, dt=0.1)
        self.assertAlmostEqual(pid.summed, 2.0, places=9)

    def test_output_stays_in_limits(self):
        """Check that output stays in limits."""
        pid = dt.Pid(gain_p=100.0, gain_i=0.0, gain_d=0.0, limit=3.0)
        self.assertAlmostEqual(pid.step(50.0, measure=0.0, dt=0.1), 3.0)
        self.assertAlmostEqual(pid.step(-50.0, measure=0.0, dt=0.1), -3.0)

    def test_the_damping_term_watches_the_measure_and_not_the_error(self):
        """Check that the damping term watches the measure and not the error."""
        pid = dt.Pid(gain_p=0.0, gain_i=0.0, gain_d=1.0, limit=100.0)
        pid.step(error=0.0, measure=0.0, dt=0.1)
        goal_moved_only = pid.step(error=5.0, measure=0.0, dt=0.1)
        self.assertAlmostEqual(goal_moved_only, 0.0, places=9)
        measure_moved = pid.step(error=5.0, measure=1.0, dt=0.1)
        self.assertLess(measure_moved, 0.0)

    def test_reset_clears_the_memory(self):
        """Check that reset clears the memory."""
        pid = dt.Pid(gain_p=0.0, gain_i=1.0, gain_d=0.0, limit=100.0)
        for _ in range(10):
            pid.step(5.0, measure=0.0, dt=0.1)
        self.assertNotAlmostEqual(pid.summed, 0.0)
        pid.reset()
        self.assertAlmostEqual(pid.summed, 0.0)
        self.assertIsNone(pid.last_measure)


class TestControl(unittest.TestCase):
    """Tests the control."""

    def test_a_drone_already_at_its_goal_spins_all_four_evenly(self):
        """Check that a drone already at its goal spins all four evenly."""
        controller = dt.Controller()
        command = controller.compute(make_plan(goto=(0.0, 0.0, 20.0)),
                                     make_reading(pos=(0.0, 0.0, 20.0)),
                                     dt=0.032)
        self.assertTrue(np.all(np.isfinite(command.motors)))
        spread = float(command.motors.max() - command.motors.min())
        self.assertAlmostEqual(spread, 0.0, places=9)

    def test_wanting_to_climb_asks_for_more_lift_than_wanting_to_sink(self):
        """Check that wanting to climb asks for more lift than wanting to sink."""
        reading = make_reading(pos=(0.0, 0.0, 20.0))
        climbing = dt.Controller().compute(make_plan(goto=(0.0, 0.0, 40.0)),
                                           reading, dt=0.032)
        sinking = dt.Controller().compute(make_plan(goto=(0.0, 0.0, 5.0)),
                                          reading, dt=0.032)
        self.assertGreater(float(climbing.motors.mean()),
                           float(sinking.motors.mean()))

    def test_a_turn_is_asked_for_diagonally_and_not_by_lifting(self):
        """Check that a turn is asked for diagonally and not by lifting."""
        controller = dt.Controller()
        reading = make_reading(pos=(0.0, 0.0, 20.0), yaw=0.0)
        straight = controller.compute(make_plan(face_rad=0.0), reading,
                                      dt=0.032).motors
        turning = dt.Controller().compute(make_plan(face_rad=0.5), reading,
                                          dt=0.032).motors
        front_left, front_right, back_left, back_right = turning
        self.assertAlmostEqual(front_left, back_right, places=9)
        self.assertAlmostEqual(front_right, back_left, places=9)
        self.assertNotAlmostEqual(front_left, front_right, places=6)
        # Turning should not change the total lift.
        self.assertAlmostEqual(float(turning.sum()), float(straight.sum()),
                               places=6)

    def test_own_speed_is_worked_out_from_two_positions(self):
        """Check that own speed is worked out from two positions."""
        controller = dt.Controller()
        first = controller.guess_own_speed(np.array([0.0, 0.0, 20.0]), 0.032)
        np.testing.assert_allclose(first, np.zeros(3))
        moved = controller.guess_own_speed(np.array([0.32, 0.0, 20.0]), 0.032)
        self.assertGreater(moved[0], 0.0)
        self.assertLessEqual(moved[0], 10.0)


class TestSafety(unittest.TestCase):
    """Tests the safety."""

    def setUp(self):
        self.safety = dt.Safety(home_world_m=[0.0, 0.0, 0.0])

    def test_a_command_that_is_not_a_number_becomes_a_plain_hover(self):
        """Check that a command that is not a number becomes a plain hover."""
        safe = self.safety.check(make_command(motors=(np.nan,) * 4),
                                 make_reading(pos=(0.0, 0.0, 20.0)))
        np.testing.assert_allclose(safe.motors, np.full(4, dt.BASE_LIFT))
        self.assertIn("command was not a number", self.safety.broken_rules)

    def test_flying_too_low_is_pushed_up_whatever_was_asked_for(self):
        """Check that flying too low is pushed up whatever was asked for."""
        asked = make_command()
        safe = self.safety.check(asked, make_reading(pos=(0.0, 0.0, 1.0)))
        self.assertTrue(np.all(safe.motors > asked.motors))
        self.assertIn("under the low limit", self.safety.broken_rules)

    def test_flying_too_high_is_pulled_down(self):
        """Check that flying too high is pulled down."""
        asked = make_command()
        safe = self.safety.check(asked,
                                 make_reading(pos=(0.0, 0.0,
                                                   dt.HIGH_LIMIT_M + 20.0)))
        self.assertTrue(np.all(safe.motors < asked.motors))
        self.assertIn("over the high limit", self.safety.broken_rules)

    def test_leaving_the_fence_stops_the_drone_being_helped_further_out(self):
        """Check that leaving the fence stops the drone being helped further out."""
        safe = self.safety.check(make_command(),
                                 make_reading(pos=(dt.FENCE_M + 50.0, 0.0,
                                                   20.0)))
        np.testing.assert_allclose(safe.motors, np.full(4, dt.BASE_LIFT))
        self.assertIn("outside the fence", self.safety.broken_rules)

    def test_motor_speeds_are_held_inside_what_a_motor_can_do(self):
        """Check that motor speeds are held inside what a motor can do."""
        safe = self.safety.check(
            make_command(motors=(-50.0, 1e6, 74.0, 74.0)),
            make_reading(pos=(0.0, 0.0, 20.0)))
        self.assertTrue(np.all(safe.motors >= 0.0))
        self.assertTrue(np.all(safe.motors <= dt.TOP_MOTOR))

    def test_the_gimbal_angle_is_held_inside_the_joint_it_drives(self):
        """Check that the gimbal angle is held inside the joint it drives."""
        safe = self.safety.check(make_command(camera_down_rad=9.0),
                                 make_reading(pos=(0.0, 0.0, 20.0)))
        self.assertLessEqual(safe.camera_down_rad, 1.5)
        self.assertGreaterEqual(safe.camera_down_rad, -0.2)

    def test_a_command_already_safe_is_passed_through_untouched(self):
        """Check that a command already safe is passed through untouched."""
        asked = make_command(motors=(70.0, 71.0, 72.0, 73.0),
                             camera_down_rad=0.4)
        safe = self.safety.check(asked, make_reading(pos=(0.0, 0.0, 20.0)))
        np.testing.assert_allclose(safe.motors, asked.motors)
        self.assertAlmostEqual(safe.camera_down_rad, asked.camera_down_rad)
        self.assertEqual(self.safety.broken_rules, [])


class TestGeometry(unittest.TestCase):
    """Tests the geometry."""

    def setUp(self):
        self.lens = lens_from_camera(0.8, 400, 240)
        self.size = (400, 240)
        self.drone = np.array([0.0, 0.0, 20.0])
        # The drone points along the world x-axis.
        self.level = np.eye(3)

    def test_lens_focal_length_matches_the_field_of_view(self):
        """Check that lens focal length matches the field of view."""
        fov_rad, width, height = 0.8, 400, 240
        expected = (width / 2.0) / math.tan(fov_rad / 2.0)
        self.assertAlmostEqual(lens_from_camera(fov_rad, width, height)[0],
                               expected, places=6)

    def test_an_unturned_drone_has_an_unturned_frame(self):
        """Check that an unturned drone has an unturned frame."""
        upright = quat_to_matrix([0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(upright, np.eye(3), atol=1e-9)
        self.assertAlmostEqual(yaw_from_matrix(upright), 0.0, places=9)

    def test_a_yaw_survives_the_trip_through_a_matrix(self):
        """Check that a yaw survives the trip through a matrix."""
        for yaw in (-2.0, -0.5, 0.0, 0.7, 2.9):
            quat = [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]
            recovered = yaw_from_matrix(quat_to_matrix(quat))
            self.assertAlmostEqual(wrap_angle(recovered - yaw), 0.0, places=9)

    def test_angles_are_folded_into_one_turn(self):
        """Check that angles are folded into one turn."""
        self.assertAlmostEqual(wrap_angle(0.0), 0.0, places=9)
        self.assertAlmostEqual(wrap_angle(2.0 * math.pi + 0.3), 0.3, places=9)
        self.assertAlmostEqual(wrap_angle(-2.0 * math.pi - 0.3), -0.3, places=9)
        # Both +pi and -pi represent the same direction.
        self.assertAlmostEqual(abs(wrap_angle(3.0 * math.pi)), math.pi,
                               places=9)
        for angle in (-20.0, -7.0, 1.0, 12.0, 99.0):
            self.assertLessEqual(abs(wrap_angle(angle)), math.pi + 1e-9)

    def test_a_pixel_survives_the_round_trip_to_the_world_and_back(self):
        """Check that a pixel survives the round trip to the world and back."""
        for cam_pitch_rad in (0.0, 0.6, 1.2):
            for pixel in ((200.0, 120.0), (250.0, 80.0), (120.0, 200.0),
                          (5.0, 5.0)):
                out_there = pixel_to_world(pixel[0], pixel[1], 25.0,
                                           self.drone, self.level,
                                           cam_pitch_rad, self.lens)
                came_back = world_to_pixel(out_there, self.drone, self.level,
                                           cam_pitch_rad, self.lens,
                                           self.size)
                self.assertIsNotNone(came_back)
                np.testing.assert_allclose(came_back, pixel, atol=1e-6)

    def test_the_centre_pixel_with_a_level_camera_is_straight_ahead(self):
        """Check that the centre pixel with a level camera is straight ahead."""
        out_there = pixel_to_world(200.0, 120.0, 25.0, self.drone,
                                   self.level, 0.0, self.lens)
        np.testing.assert_allclose(out_there, np.array([25.0, 0.0, 20.0]),
                                   atol=1e-9)

    def test_a_camera_turned_straight_down_looks_below_the_drone(self):
        """Check that a camera turned straight down looks below the drone."""
        out_there = pixel_to_world(200.0, 120.0, 25.0, self.drone,
                                   self.level, math.pi / 2.0, self.lens)
        np.testing.assert_allclose(out_there, np.array([0.0, 0.0, -5.0]),
                                   atol=1e-9)

    def test_right_and_down_in_the_picture_are_right_and_down_in_the_world(self):
        """Check that right and down in the picture are right and down in the world."""
        to_the_right = pixel_to_world(300.0, 120.0, 25.0, self.drone,
                                      self.level, 0.0, self.lens)
        self.assertLess(to_the_right[1], self.drone[1])
        lower_down = pixel_to_world(200.0, 200.0, 25.0, self.drone,
                                    self.level, 0.0, self.lens)
        self.assertLess(lower_down[2], self.drone[2])

    def test_the_drone_heading_turns_the_measurement_with_it(self):
        """Check that the drone heading turns the measurement with it."""
        nose_north = np.array([[0.0, -1.0, 0.0],
                               [1.0, 0.0, 0.0],
                               [0.0, 0.0, 1.0]])
        out_there = pixel_to_world(200.0, 120.0, 25.0, self.drone,
                                   nose_north, 0.0, self.lens)
        np.testing.assert_allclose(out_there, np.array([0.0, 25.0, 20.0]),
                                   atol=1e-9)

    def test_a_point_the_camera_cannot_see_has_no_pixel(self):
        """Check that a point the camera cannot see has no pixel."""
        behind = world_to_pixel(np.array([-10.0, 0.0, 20.0]), self.drone,
                                self.level, 0.0, self.lens, self.size)
        self.assertIsNone(behind)
        almost_touching = world_to_pixel(np.array([0.4, 0.0, 20.0]),
                                         self.drone, self.level, 0.0,
                                         self.lens, self.size)
        self.assertIsNone(almost_touching)
        off_the_side = world_to_pixel(np.array([10.0, 50.0, 20.0]),
                                      self.drone, self.level, 0.0,
                                      self.lens, self.size)
        self.assertIsNone(off_the_side)

    def test_the_gimbal_turn_is_a_true_rotation(self):
        """Check that the gimbal turn is a true rotation."""
        turned = pitch_matrix(0.7)
        np.testing.assert_allclose(turned.T @ turned, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(turned)), 1.0, places=12)
        np.testing.assert_allclose(turned.T, pitch_matrix(-0.7), atol=1e-12)


class TestDepth(unittest.TestCase):
    """Tests the depth."""

    def setUp(self):
        self.box = (100, 60, 60, 30)
        self.rows = slice(70, 80)
        self.cols = slice(120, 140)

    def blank(self, fill):
        return np.full((240, 400), fill, np.float32)

    def test_a_flat_surface_reads_its_own_distance(self):
        """Check that a flat surface reads its own distance."""
        self.assertAlmostEqual(depth_in_box(self.blank(12.5), self.box),
                               12.5, places=4)

    def test_only_the_middle_of_the_box_is_read(self):
        """Check that only the middle of the box is read."""
        picture = self.blank(150.0)
        picture[self.rows, self.cols] = 20.0
        self.assertAlmostEqual(depth_in_box(picture, self.box), 20.0,
                               places=4)

    def test_a_few_wild_readings_do_not_move_the_answer(self):
        """Check that a few wild readings do not move the answer."""
        picture = self.blank(150.0)
        picture[self.rows, self.cols] = 20.0
        picture[70:73, self.cols] = 190.0
        self.assertAlmostEqual(depth_in_box(picture, self.box), 20.0,
                               places=4)

    def test_nothing_is_returned_when_the_sensor_gave_nothing(self):
        """Check that nothing is returned when the sensor gave nothing."""
        self.assertIsNone(depth_in_box(self.blank(np.inf), self.box))

    def test_readings_too_near_or_too_far_are_thrown_away(self):
        """Check that readings too near or too far are thrown away."""
        self.assertIsNone(depth_in_box(self.blank(0.2), self.box))
        self.assertIsNone(depth_in_box(self.blank(500.0), self.box))

    def test_nothing_is_returned_when_too_few_readings_survive(self):
        """Check that nothing is returned when too few readings survive."""
        picture = self.blank(np.inf)
        picture[70:72, 120:122] = 15.0
        self.assertIsNone(depth_in_box(picture, self.box))


if __name__ == "__main__":
    unittest.main(verbosity=2)
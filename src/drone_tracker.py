"""Drone target tracker for Webots. Same design as the AirSim version.
MISSION
    The drone must keep watching a moving thing on the ground while
    keeping a fixed distance and height from it, staying inside a safe
    box of air, and not losing it when some other thing gets in the way.
THE LOOP, ONCE EVERY STEP
    SENSE       read camera, depth, position, angles, turn rates
    ESTIMATE    where the thing is and how fast it moves, in world frame
    SUPERVISOR  pick the state from what was seen and how sure we are
    PLAN        pick a goal point in the world for this state
    CONTROL     turn the goal into four propeller speeds
    SAFETY      check every command before it goes out
    ACT         send the speeds to the motors
    TELEMETRY   write down everything needed to explain a failure
    The parts below are laid out in that same order, so reading the file
    from top to bottom walks one step of the loop. A part is never read
    before the part that feeds it.
WHERE THE FRAMES ARE
    All four frames and every change between them live in geometry.py.
    That file is pure maths with no memory and no Webots in it.
WHAT IS MEASURED, ESTIMATED, COMMANDED
    measured    camera picture, depth picture, own position, own angles,
                own turn rates, the clock
    estimated   own speed, thing position, thing speed, how unsure we
                are about the thing, distance to the thing
    commanded   four propeller speeds, gimbal pitch
HOW THE THING IS FOUND, EVERY FRAME
    A detector answers "which pixels are a car" from nothing, on every
    frame. That is why there is no stored picture of the thing, no
    colour model, no template, and no separate way of looking for it
    again after it is lost. Losing it and finding it are the same
    operation, so there is nothing to drift and nothing to go stale.
    The one thing the simulator is still asked is WHERE TO POINT the
    camera before anything has been seen, so that the first look has
    the car somewhere in the picture. It never decides WHAT to follow.
    A search pattern replaces that later and nothing else moves.
WHERE THE TRUTH GOES
    The Supervisor also knows where the car really is. That number is
    written into the LOG and nowhere else. Nothing in the control path
    reads it. A run that marks its own homework proves only that it is
    consistent with itself, so the truth is kept on the other side of
    that line on purpose.
WHERE THE TESTS LIVE
    Small parts with no Webots in them are tested in
    test_drone_tracker.py. Comments below say which test covers which
    design failure. Asserts inside this file are only for setup faults
    that must never happen at all, because a crash in flight is worse
    than a bad number.
Needs numpy, opencv, and ultralytics.
"""
from __future__ import annotations
import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
import cv2
import numpy as np
import hashlib, inspect, os, time as _t
from geometry import (
    depth_in_box,
    lens_from_camera,
    pixel_to_world,
    quat_to_matrix,
    world_to_pixel,
    wrap_angle,
    yaw_from_matrix,
)


# Webots is only there when this runs as a controller. The test file
# brings this module in without Webots, so the import is allowed to fail.
try:
    from controller import Robot, Supervisor
    HAVE_WEBOTS = True
except ImportError:
    Robot = None
    Supervisor = None
    HAVE_WEBOTS = False
# The detector is only there when this runs for real, for the same
# reason, so the test file can still bring in the maths without it.
try:
    from ultralytics import YOLO
    HAVE_YOLO = True
except ImportError:
    YOLO = None
    HAVE_YOLO = False
# CONSTANTS. Every number here is held fixed for the whole flight.
# CONSTANT: how the drone should sit behind and over the thing.
FOLLOW_BACK_M = 12.0        # metres, flat distance behind the thing
FOLLOW_UP_M = 8.0           # metres, height over the thing
# CONSTANT: the thing to point the camera at before anything is seen.
CAR_DEF = "TARGET_CAR"      # DEF name of the car in the scene tree
# CONSTANT: the detector. IMGSZ is what the picture is blown up to
# before it is looked at: the camera is 400 wide and the car is only
# about 34 pixels across, so at too small a size the car is lost in the
# coarsest feature map. CAR_CLASSES is what does the real work of
# telling a car from a windmill, which came back as "kite" and "chair"
# and is thrown away here before any threshold is applied.
# DETECT_EVERY is how many steps pass between looks. The detector costs
# far more than one timestep, and the filter carries the guess forward
# on predict in between, so a skipped step costs 8 cm of car movement.
YOLO_WEIGHTS = "yolov8n.pt"
DETECT_IMGSZ = 640          # smallest size the smoke test still found it at
DETECT_CONF = 0.06          # windmill noise sat at 0.14, the car at 0.70
DETECT_EVERY = 4            # steps between looks
CAR_CLASSES = (2, 7)        # COCO car and truck
# CONSTANT: whether to open windows showing what the tracker is holding.
# A log says the box was accepted. It cannot say the box was round the
# car, and those two look identical in every number written down.
SHOW_VIEW = True
SHOW_FAR_M = 50.0           # metres, the depth shown as full white
# CONSTANT: limits on what may be commanded.
TOP_SPEED_MPS = 8.0       # metres a second, world frame
TOP_CLIMB_MPS = 2.0         # metres a second, up is positive
TOP_TILT_RAD = 0.10         # radians, about 20 degrees
TOP_TURN_RAD_S = 1.2        # radians a second
TURN_FIRST_RAD = 0.35       # about 20 degrees. Turn toward the thing before
                            # flying at it, so the lean is nearly all pitch and
                            # the roll times pitch cross term stays near zero.
# CONSTANT: the safe box of air. World frame, height is positive z.
LOW_LIMIT_M = 3.0           # metres, never go under this
HIGH_LIMIT_M = 60.0         # metres, never go over this
FENCE_M = 150.0             # metres, flat distance from the start point
# CONSTANT: when the picture is believed, and when it is not.
MISS_LIMIT = 5              # bad frames in a row before we say it is hidden
GUESS_SECONDS = 6.0         # seconds of guessing before we start looking
SEARCH_SECONDS = 30.0       # seconds of looking before we go home
JUMP_LIMIT_M = 10.0         # a measure farther than this from the guess is false
GATE_MIN_PX = 40.0          # smallest search gate, in pixels
GIVE_IN_AFTER = 15          # refused measures in a row before the guess is rebuilt
# CONSTANT: how much the filter trusts motion against measurement.
MOVE_NOISE_POS = 0.5
MOVE_NOISE_SPEED = 3.0
MEASURE_NOISE_M = 0.8
# CONSTANT: gains of the motor mixing layer, taken from the Webots
# Mavic sample controller and kept the same.
BASE_LIFT = 74.0            # propeller speed that roughly holds height
LIFT_OFFSET = 0.6
LIFT_GAIN = 3.0
LIFT_DAMP = 0.3           # how hard a climb or sink is resisted
ROLL_GAIN = 5.0
PITCH_GAIN = 3.0
ROLL_CMD_GAIN = ROLL_GAIN   # achieved roll then equals commanded roll
PITCH_CMD_GAIN = PITCH_GAIN
YAW_GAIN = 0.5
YAW_DAMP = 0.0              # rate damping on the nose
TOP_MOTOR = 576.0           # radians a second, highest propeller speed
# CONSTANT: sign of the motor mixing. Set to -1 if the drone tips the
# wrong way on the first flight. This is the one number that cannot be
# checked without running Webots, so it is kept on its own line.
PITCH_SIGN = 1.0           # nose goes down to move forward
ROLL_SIGN = -1.0
CAMERA_DOWN_SIGN = 1.0      # +1 if a positive gimbal angle tips the lens down
def fingerprint():
    path = os.path.abspath(__file__)
    print("=" * 60)
    print(f"file   {path}")
    print(f"mtime  {_t.ctime(os.path.getmtime(path))}")
    print(f"md5    {hashlib.md5(open(path, 'rb').read()).hexdigest()}")
    print(f"BASE_LIFT={BASE_LIFT}  PITCH_SIGN={PITCH_SIGN}  ROLL_SIGN={ROLL_SIGN}")
    print(f"TURN_SIGNS={Motors.TURN_SIGNS}")
    print(f"YOLO {YOLO_WEIGHTS} imgsz={DETECT_IMGSZ} conf={DETECT_CONF} "
          f"every={DETECT_EVERY} classes={CAR_CLASSES}")
    print(inspect.getsource(Motors.send))
    print("=" * 60)
class State(Enum):
    """SUPERVISOR states. Named the way the design checklist names them.
    This is not the Webots Supervisor node. It is the layer that picks
    the behaviour. The two share a word and nothing else.
    Kept up here with the constants because three different layers below
    need to speak about states, so it is shared words rather than the
    property of any one layer.
    """
    STARTING = auto()    # climbing, no thing picked yet
    FOLLOWING = auto()   # the picture is good every frame
    GUESSING_NEXT_POS = auto()  # hidden, so flying on the guess instead
    SEARCHING = auto()   # the guess is old, going round the last place
    GOING_HOME = auto()  # giving up, flying back to the start
# STEP 1 of the loop. SENSE.
# Reading the devices, and turning a picture into one world position.
@dataclass
class Reading:
    """One set of MEASURED values, all taken at the same moment.
    Picture and position must travel together. An old position with a
    new picture would put every world point in the wrong place.
    """
    frame_bgr: np.ndarray          # MEASURED, image frame, colours
    depth_m: np.ndarray            # MEASURED, camera frame, metres
    pos_world_m: np.ndarray        # MEASURED, world frame, metres, up is plus
    body_to_world: np.ndarray      # MEASURED, turn form from angles
    yaw_rad: float                 # MEASURED, world frame
    roll_rad: float                # MEASURED, body frame
    pitch_rad: float               # MEASURED, body frame
    turn_rates: np.ndarray         # MEASURED, body frame, radians a second
    time_s: float                  # MEASURED, seconds since start
class Sensors:
    """Finds the Webots devices and turns them on.
    DESIGN FAILURE, a part is missing: the drone cannot fly blind, so a
    missing camera, depth camera, position or angle sensor stops the run
    at setup with an assert. This is a setup fault that must never
    happen, not a thing to handle in the air.
    """
    def __init__(self, robot, step_ms):
        self.robot = robot
        self.step_ms = step_ms
        self.camera = self._find("Camera")
        self.depth = self._find("RangeFinder")
        self.gps = self._find("GPS")
        self.imu = self._find("InertialUnit")
        self.gyro = self._find("Gyro")
        # The gimbal is a motor swinging a weight, so the angle it has
        # REACHED is not the angle it was told to go to. Every world
        # position worked out from a pixel is turned by that difference,
        # and nothing complains, so the measured angle is read here.
        self.gimbal_sensor = robot.getDevice("camera pitch sensor")
        # These asserts guard the setup, not the flight.
        assert self.camera is not None, "no Camera on this robot"
        assert self.gps is not None, "no GPS on this robot"
        assert self.imu is not None, "no InertialUnit on this robot"
        for part in (self.camera, self.depth, self.gps, self.imu, self.gyro,
                     self.gimbal_sensor):
            if part is not None:
                part.enable(step_ms)
        self.width = self.camera.getWidth()
        self.height = self.camera.getHeight()
        # MEASURED, then held CONSTANT for the flight.
        self.lens = lens_from_camera(self.camera.getFov(),
                                     self.width, self.height)
        # MEASURED, then held CONSTANT. How many pixels one radian is
        # worth at the middle of the picture, used to size the first box.
        self.focal_px = (self.width / 2.0) / math.tan(self.camera.getFov() / 2.0)
        self.has_depth = self.depth is not None
    def _find(self, kind):
        for i in range(self.robot.getNumberOfDevices()):
            part = self.robot.getDeviceByIndex(i)
            if type(part).__name__ == kind:
                return part
        return None
    def read(self):
        """SENSE: take one full set of readings.
        DESIGN FAILURE, sensor returns nothing: the camera gives no bytes
        on the very first steps, so None comes back and the caller simply
        skips that turn of the loop.
        """
        raw = self.camera.getImage()
        if raw is None:
            return None
        # Webots hands over four bytes a pixel in blue, green, red, spare
        # order. The first three are already what OpenCV wants.
        frame = np.frombuffer(raw, np.uint8).reshape(
            self.height, self.width, 4)[:, :, :3].copy()
        if self.has_depth:
            depth = np.array(self.depth.getRangeImage(), np.float32).reshape(
                self.depth.getHeight(), self.depth.getWidth())
        else:
            depth = np.full((self.height, self.width), np.inf, np.float32)
        # get the current pos of the drone whereever it is in world frame
        pos = np.array(self.gps.getValues(), dtype=float)
        turn_form = quat_to_matrix(self.imu.getQuaternion())
        roll, pitch, _ = self.imu.getRollPitchYaw()
        rates = (np.array(self.gyro.getValues(), dtype=float)
                 if self.gyro is not None else np.zeros(3))
        return Reading(frame_bgr=frame, depth_m=depth, pos_world_m=pos,
                       body_to_world=turn_form,
                       yaw_rad=yaw_from_matrix(turn_form),
                       roll_rad=roll, pitch_rad=pitch, turn_rates=rates,
                       time_s=self.robot.getTime())
    def gimbal_now_rad(self, asked_for_rad):
        """MEASURED: the angle the gimbal has actually reached.
        Falls back to the angle it was told to go to when the robot has
        no sensor on that joint, because a slightly wrong angle beats no
        angle at all.
        """
        if self.gimbal_sensor is None:
            return asked_for_rad
        return CAMERA_DOWN_SIGN * float(self.gimbal_sensor.getValue())
class Perception:
    """Finds the thing in the picture and gives back a world position.
    ESTIMATED output, because a pixel box plus a depth reading is a
    guess about where a solid thing is, not a direct reading of it.
    The detector is asked from nothing every frame, so there is no state
    here that can drift. What used to be three ways of looking, one to
    take hold, one to keep hold, and one to find it again, is now one.
    """
    def __init__(self, lens, size):
        self.lens = lens          # CONSTANT for the flight
        self.size = size          # CONSTANT, width and height in pixels
        assert HAVE_YOLO, "ultralytics is not installed for this python"
        self.model = YOLO(YOLO_WEIGHTS)   # CONSTANT once loaded
        self.misses = 0
        self.since_look = 0       # steps since the detector last ran
        self.last_conf = 0.0      # MEASURED, kept only for the log
        self.last_ms = 0.0        # MEASURED, how long the detector took
        # MEASURED, every box this step, kept only for the log. The gate
        # below keeps one and throws the rest away, so without this the
        # log could only ever show what survived, and the question "what
        # was rejected, and how sure was it" would have no answer.
        self.last_all = []

    def _pick(self, boxes, reading, cam_pitch_rad, guess_pos_world, doubt_m):
        """Nearest the prediction wins, not the most confident.
        A house scoring 0.71 fifty metres off the prediction should never
        take the track from a car scoring 0.42 where the car is. The gate
        is how wrong the PREDICTION could be, so it grows with doubt: a
        filter that has been guessing for three seconds has earned less
        right to be picky than one that saw the car last frame.
        """
        if guess_pos_world is None:
            return max(boxes, key=lambda one: float(one.conf))
        # FRAME CHANGE: where the guess should land in the picture.
        spot = world_to_pixel(guess_pos_world, reading.pos_world_m,
                              reading.body_to_world, cam_pitch_rad,
                              self.lens, self.size)
        if spot is None:
            return max(boxes, key=lambda one: float(one.conf))
        far = float(np.linalg.norm(guess_pos_world - reading.pos_world_m))
        # Metres of doubt into pixels of gate, at that range.
        gate = max(GATE_MIN_PX, doubt_m * self.lens[0] / max(far, 1.0))
        def off(one):
            x1, y1, x2, y2 = [float(n) for n in one.xyxy[0]]
            return math.hypot((x1 + x2) / 2.0 - spot[0],
                              (y1 + y2) / 2.0 - spot[1])
        near = min(boxes, key=off)
        return near if off(near) <= gate else None


    def look(self, reading, cam_pitch_rad, guess_pos_world=None, doubt_m=0.0):
        """SENSE and ESTIMATE for one frame.
        Gives back (box, world position), or (None, None) when no car is
        in the picture, or (box, None) when one is but the depth in it is
        not usable.
        DESIGN FAILURE, the box drifts onto the wrong thing: this is what
        a tracker does and a detector cannot. There is no box carried
        over from the last frame to slide anywhere. A windmill came back
        as "kite" and "chair" and is dropped by CAR_CLASSES before any
        threshold is looked at.
        DESIGN FAILURE, two cars at once: the most confident one wins,
        which is enough while there is only one. Telling two apart needs
        association, and that belongs in a tracker like ByteTrack.
        """
        # Not every step. A skipped step is NOT a miss: the filter
        # carries the guess forward on predict, so nothing is lost
        # except the 8 cm the car moves while we are not looking.
        self.since_look += 1
        if self.since_look < DETECT_EVERY:
            self.last_ms = 0.0
            self.last_all = []
            return None, None
        self.since_look = 0
        began = time.perf_counter()
        found = self.model(reading.frame_bgr, imgsz=DETECT_IMGSZ,
                           conf=DETECT_CONF, classes=list(CAR_CLASSES),
                           verbose=False)[0]
        self.last_ms = (time.perf_counter() - began) * 1000.0
        # Everything the detector said, before the gate throws any of it
        # away. Written down here and used by nothing in the control path.
        self.last_all = [(float(one.conf),) +
                         tuple(float(n) for n in one.xyxy[0])
                         for one in found.boxes]
        if len(found.boxes) == 0:
            self.misses += 1
            self.last_conf = 0.0
            return None, None
        best = self._pick(found.boxes, reading, cam_pitch_rad,
                          guess_pos_world, doubt_m)
        if best is None:
            self.misses += 1
            self.last_conf = 0.0
            return None, None
        self.last_conf = float(best.conf)
        x1, y1, x2, y2 = [float(n) for n in best.xyxy[0]]
        box = (x1, y1, x2 - x1, y2 - y1)
        # One good frame wipes out every earlier miss. The AirSim version
        # added misses up over the whole flight, so a few odd frames far
        # apart sent it looking while the thing was in plain view.
        # Covered by test_drone_tracker.py, test_one_good_frame_clears_misses.
        self.misses = 0
        depth = depth_in_box(reading.depth_m, box)
        if depth is None:
            return box, None
        # FRAME CHANGE: image plus depth into world.
        u = box[0] + box[2] / 2.0
        v = box[1] + box[3] / 2.0
        here = pixel_to_world(u, v, depth, reading.pos_world_m,
                              reading.body_to_world, cam_pitch_rad, self.lens)
        return box, here


# STEP 2 of the loop. ESTIMATE.
# Where the thing is and how fast it goes.
# Tested in test_drone_tracker.py, class TestFilter.
class TargetFilter:
    """A Kalman filter for the thing, in the WORLD frame.
    The state is six numbers: position and speed. The motion model is
    the simplest one there is, position moves forward at the last speed
    and the speed is taken as fixed. Any real change of speed, a turn or
    a stop, is paid for by the move noise.
    It is kept in the world frame on purpose. In the image frame every
    turn of the drone would look like motion of the thing, and the speed
    estimate would be rubbish.
    ESTIMATED: position, speed, and how unsure we are.
    """
    def __init__(self, first_pos_world):
        self.guess = np.hstack([first_pos_world, np.zeros(3)]).astype(float)
        # Sure about position, since we have just seen it. Not at all
        # sure about speed, since one look says nothing about motion.
        self.spread = np.diag([2.0] * 3 + [25.0] * 3)
        self.watch = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.measure_noise = np.eye(3) * MEASURE_NOISE_M
    def predict(self, dt):
        """Step the guess forward in time by dt seconds.
        The spread grows by the move noise, because the thing may have
        changed its motion while we were not looking. The growth is
        larger for a larger dt, which is why the true dt matters.
        """
        step = np.eye(6)
        step[:3, 3:] = np.eye(3) * dt
        grow = np.diag([MOVE_NOISE_POS * dt] * 3 + [MOVE_NOISE_SPEED * dt] * 3)
        self.guess = step @ self.guess
        self.spread = step @ self.spread @ step.T + grow
    def update(self, measured_pos_world):
        """Fold one measured position into the guess.
        DESIGN FAILURE, measurement is not possible: a measure far from
        the guess almost always means the box has slipped onto the thing
        that got in the way, so it is thrown out and False comes back.
        Covered by test_drone_tracker.py, test_ignores_a_wild_jump.
        """
        z = np.asarray(measured_pos_world, dtype=float)
        if np.linalg.norm(z - self.guess[:3]) > JUMP_LIMIT_M:
            return False
        gap = z - self.watch @ self.guess
        spread_seen = self.watch @ self.spread @ self.watch.T + self.measure_noise
        weight = self.spread @ self.watch.T @ np.linalg.inv(spread_seen)
        self.guess = self.guess + weight @ gap
        self.spread = (np.eye(6) - weight @ self.watch) @ self.spread
        return True
    @property
    def pos(self):
        """ESTIMATED: thing position, metres, world frame."""
        return self.guess[:3]
    @property
    def speed(self):
        """ESTIMATED: thing speed, metres a second, world frame."""
        return self.guess[3:]
    @property
    def doubt(self):
        """ESTIMATED: one number for how unsure the position is, metres."""
        return math.sqrt(float(np.trace(self.spread[:3, :3])))
# STEP 3 of the loop. SUPERVISOR.
# Picks the state. Owns no maths.
# Tested in test_drone_tracker.py, class TestModes.
class StateChooser:
    """Decides what the drone is doing right now, and says why.
    Every change of state writes down its reason, because when a flight
    goes wrong the useful question is not whether it failed but which
    layer failed.
    """
    def __init__(self):
        self.state = State.STARTING
        self.reason = "just switched on"
        self.since_s = 0.0
    def _switch(self, new_state, why, now_s):
        if new_state is not self.state:
            self.state = new_state
            self.reason = why
            self.since_s = now_s
    def choose(self, now_s, have_thing, saw_it, misses):
        """SUPERVISOR: pick the state for this step.
        have_thing  is there a filter running at all
        saw_it      did the picture give a good box this step
        misses      bad frames in a row
        """
        if not have_thing:
            self._switch(State.STARTING, "no thing picked yet", now_s)
            return self.state
        if saw_it:
            self._switch(State.FOLLOWING, "picture is good", now_s)
            return self.state
        if self.state is State.FOLLOWING and misses >= MISS_LIMIT:
            self._switch(State.GUESSING_NEXT_POS, "thing is hidden", now_s)
        elif self.state is State.GUESSING_NEXT_POS:
            if now_s - self.since_s > GUESS_SECONDS:
                self._switch(State.SEARCHING, "guess has gone stale", now_s)
        elif self.state is State.SEARCHING:
            if now_s - self.since_s > SEARCH_SECONDS:
                self._switch(State.GOING_HOME, "looking took too long", now_s)
        return self.state
# STEP 4 of the loop. PLAN.
# Where the drone should be. No motors here.
# Tested in test_drone_tracker.py, class TestPlan.
@dataclass
class Plan:
    """One goal for this step. All world frame, metres and radians."""
    goto_world_m: np.ndarray     # COMMANDED goal for the position layer
    face_rad: float              # COMMANDED goal for the nose
    camera_down_rad: float       # COMMANDED goal for the gimbal
    lead_speed_mps: np.ndarray   # ESTIMATED thing speed, passed on as help
class Planner:
    """Turns a state plus a guess into a goal point.
    The goal sits on the line from the thing back toward the drone, at a
    fixed flat distance, and above the thing by a fixed height. Keeping
    the goal on that line means the drone slides round the thing rather
    than cutting across it.
    """
    def __init__(self, home_world_m):
        self.home = np.asarray(home_world_m, dtype=float)   # CONSTANT
        self.ring_angle_rad = 0.0
    @staticmethod
    def _camera_down(drone_pos, thing_pos):
        """COMMANDED: how far to tip the camera so the thing is centred.
        The AirSim version had no gimbal, so with a fixed forward camera
        the thing sat far below the picture and was never seen. Here the
        angle is worked out every step instead.
        """
        flat = float(np.linalg.norm(thing_pos[:2] - drone_pos[:2]))
        drop = float(drone_pos[2] - thing_pos[2])
        return math.atan2(drop, max(flat, 0.1))
    def make(self, state, drone_pos_world, thing_filter, dt, yaw_now_rad,
             seed_world_m=None):
        thing = thing_filter.pos if thing_filter else self.home
        speed = thing_filter.speed if thing_filter else np.zeros(3)
        if state in (State.FOLLOWING, State.GUESSING_NEXT_POS):
            back = drone_pos_world[:2] - thing[:2]
            far = float(np.linalg.norm(back))
            if far < 1e-3:
                back = np.array([1.0, 0.0])
                far = 1.0
            back = back / far
            goto = np.array([thing[0] + back[0] * FOLLOW_BACK_M,
                             thing[1] + back[1] * FOLLOW_BACK_M,
                             thing[2] + FOLLOW_UP_M])
            face = math.atan2(thing[1] - drone_pos_world[1],
                              thing[0] - drone_pos_world[0])
            return Plan(goto, face, self._camera_down(drone_pos_world, thing),
                        speed)
        if state is State.SEARCHING:
            # Go round the last known place. The ring grows with time,
            # because the space where the thing might be grows with time.
            self.ring_angle_rad += 0.5 * dt
            grow = FOLLOW_BACK_M + 5.0
            goto = np.array([thing[0] + grow * math.cos(self.ring_angle_rad),
                             thing[1] + grow * math.sin(self.ring_angle_rad),
                             thing[2] + FOLLOW_UP_M])
            face = math.atan2(thing[1] - drone_pos_world[1],
                              thing[0] - drone_pos_world[0])
            return Plan(goto, face, self._camera_down(drone_pos_world, thing),
                        np.zeros(3))
        if state is State.GOING_HOME:
            goto = np.array([self.home[0], self.home[1],
                             self.home[2] + FOLLOW_UP_M])
            return Plan(goto, yaw_now_rad, 0.0, np.zeros(3))
        # STARTING: climb straight up and wait to be given a thing. The
        # nose and the camera are aimed at where the thing is going to be
        # picked from, because a box cannot be drawn round something that
        # is not in the picture. With nothing to aim at, hold the heading
        # we already have, since world zero is a turn nobody wanted.
        goto = np.array([drone_pos_world[0], drone_pos_world[1],
                        self.home[2] + FOLLOW_UP_M])
        if seed_world_m is None:
            face = math.atan2(goto[1] - drone_pos_world[1], goto[0] - drone_pos_world[0])
            return Plan(goto, face, 0.0, np.zeros(3))
        face = math.atan2(seed_world_m[1] - drone_pos_world[1],
                          seed_world_m[0] - drone_pos_world[0])
        return Plan(goto, face,
                    self._camera_down(drone_pos_world, seed_world_m),
                    np.zeros(3))
# STEP 5 of the loop. CONTROL.
# Goal point down to four propeller speeds.
# Tested in test_drone_tracker.py, classes TestPid and TestControl.
class Pid:
    """Output equals gain_p times error, plus gain_i times the summed
    error, plus gain_d times how fast the measure changes.
    The summed part is held inside a band. Without the band a long error
    would build up so much push that the drone would fly far past the
    mark and be slow to come back.
    The changing part is taken from the MEASURE and not from the error,
    so moving the goal does not give a sudden kick to the output.
    DESIGN FAILURE, controller saturates: the output is always clamped,
    and the summed part stops growing at its own limit.
    Covered by test_drone_tracker.py, test_output_stays_in_limits.
    """
    def __init__(self, gain_p, gain_i, gain_d, limit, sum_limit=2.0):
        self.gain_p, self.gain_i, self.gain_d = gain_p, gain_i, gain_d
        self.limit, self.sum_limit = limit, sum_limit
        self.summed = 0.0
        self.last_measure = None
    def step(self, error, measure, dt):
        self.summed = float(np.clip(self.summed + error * dt,
                                    -self.sum_limit, self.sum_limit))
        change = 0.0
        if self.last_measure is not None and dt > 1e-6:
            change = -(measure - self.last_measure) / dt
        self.last_measure = measure
        out = (self.gain_p * error + self.gain_i * self.summed
               + self.gain_d * change)
        return float(np.clip(out, -self.limit, self.limit))
    def reset(self):
        self.summed = 0.0
        self.last_measure = None
@dataclass
class Command:
    """COMMANDED values leaving the control layer, before safety."""
    motors: np.ndarray           # four propeller speeds, radians a second
    camera_down_rad: float       # gimbal angle
    want_speed_mps: np.ndarray   # world frame, kept only for the log
    want_tilt_rad: tuple         # roll and pitch wanted, body frame
    error_m: np.ndarray          # world frame, goal minus where we are
class Controller:
    """Three layers stacked, because Webots takes nothing else.
    AirSim accepted a speed and did the rest out of sight. Webots takes
    only propeller speeds, so all of it is written out here:
        goal point  ->  wanted speed        (position layer)
        wanted speed ->  wanted tilt        (speed layer)
        wanted tilt  ->  four motor speeds  (tilt and lift layer)
    The tilt and lift layer keeps the shape and the gains of the Webots
    Mavic sample controller, so it is known to fly.
    """
    def __init__(self):
        self.east = Pid(0.9, 0.02, 0.25, TOP_SPEED_MPS)
        self.north = Pid(0.9, 0.02, 0.25, TOP_SPEED_MPS)
        self.up = Pid(0.9, 0.02, 0.20, TOP_CLIMB_MPS)
        self.last_pos_world = None
        self.own_speed_mps = np.zeros(3)   # ESTIMATED, world frame
    def guess_own_speed(self, pos_world, dt):
        """ESTIMATE: own speed, by how much the measured position moved.
        Webots has no speed sensor on the drone, so speed is worked out
        from two positions. A small smoothing keeps the step to step
        noise of the position sensor from shaking the tilt command.
        """
        if self.last_pos_world is None or dt <= 1e-6:
            self.last_pos_world = pos_world.copy()
            return self.own_speed_mps
        raw = (pos_world - self.last_pos_world) / dt
        self.own_speed_mps = 0.7 * self.own_speed_mps + 0.3 * raw
        self.last_pos_world = pos_world.copy()
        return self.own_speed_mps
    def compute(self, plan, reading, dt):
        """CONTROL: goal in, motor speeds out."""
        pos = reading.pos_world_m
        # Layer one: where we want to be, into how fast we want to go.
        # The thing's own speed is added straight in as help. Without it
        # a plain P controller always lags by about the thing's speed
        # divided by the gain. With it, that steady lag goes away.
        gap = plan.goto_world_m - pos
        want_speed = np.array([
            plan.lead_speed_mps[0] + self.east.step(gap[0], pos[0], dt),
            plan.lead_speed_mps[1] + self.north.step(gap[1], pos[1], dt),
            plan.lead_speed_mps[2] + self.up.step(gap[2], pos[2], dt),
        ])
        fast = float(np.linalg.norm(want_speed[:2]))
        if fast > TOP_SPEED_MPS:
            want_speed[:2] *= TOP_SPEED_MPS / fast
        # Layer two: how fast we want to go, into how far to tip.
        # A quadcopter moves by leaning, so a speed error becomes a tilt.
        # FRAME CHANGE: world speed into body speed, by turning it back
        # through the yaw. Forward and left are what the tilt layer needs.
        now_speed = self.guess_own_speed(pos, dt)
        c, s = math.cos(reading.yaw_rad), math.sin(reading.yaw_rad)
        to_body = np.array([[c, s], [-s, c]])
        want_body = to_body @ want_speed[:2]
        now_body = to_body @ now_speed[:2]
        want_pitch = PITCH_SIGN * float(np.clip(
            0.12 * (want_body[0] - now_body[0]), -TOP_TILT_RAD, TOP_TILT_RAD))
        want_roll = ROLL_SIGN * float(np.clip(
            0.12 * (want_body[1] - now_body[1]), -TOP_TILT_RAD, TOP_TILT_RAD))
        # Layer three: wanted tilt and wanted height, into motor speeds.
        # The big gain acts on the MEASURED angle. The WANTED angle is a
        # separate push with its OWN gain, set equal to the big one so
        # that the tilt actually reached equals the tilt asked for. One
        # shared gain for both axes cannot do that, because roll and
        # pitch do not have the same big gain.
        roll_push = (ROLL_GAIN * np.clip(reading.roll_rad, -1.0, 1.0)
             - ROLL_CMD_GAIN * want_roll
             + reading.turn_rates[0])
        pitch_push = (PITCH_GAIN * np.clip(reading.pitch_rad, -1.0, 1.0)
              - PITCH_CMD_GAIN * want_pitch
              + reading.turn_rates[1])
        turn_push = YAW_GAIN * float(np.clip(
            wrap_angle(plan.face_rad - reading.yaw_rad),
            -TOP_TURN_RAD_S, TOP_TURN_RAD_S)) - YAW_DAMP * reading.turn_rates[2]
        height_gap = plan.goto_world_m[2] - pos[2]
        lift_push = (LIFT_GAIN * float(np.clip(height_gap + LIFT_OFFSET, -1.0, 1.0) ** 3)
             - LIFT_DAMP * float(now_speed[2]))
        base = BASE_LIFT + lift_push
        
        # motor values
        front_left = base - roll_push + pitch_push - turn_push
        front_right = base + roll_push + pitch_push + turn_push
        back_left = base - roll_push - pitch_push + turn_push
        back_right = base + roll_push - pitch_push - turn_push
        return Command(
            motors=np.array([front_left, front_right, back_left, back_right]),
            camera_down_rad=plan.camera_down_rad,
            want_speed_mps=want_speed,
            want_tilt_rad=(want_roll, want_pitch),
            error_m=gap)
    def reset(self):
        for one in (self.east, self.north, self.up):
            one.reset()
# STEP 6 of the loop. SAFETY.
# The last word before anything is sent out.
# Tested in test_drone_tracker.py, class TestSafety.
class Safety:
    """Checks every command. Nothing reaches a motor without passing here.
    The rule is that safety may only make a command weaker or turn it
    round. It never asks for more than the control layer asked for.
    """
    def __init__(self, home_world_m):
        self.home = np.asarray(home_world_m, dtype=float)   # CONSTANT
        self.broken_rules = []
    def check(self, command, reading):
        """SAFETY: give back a command that is safe to send."""
        self.broken_rules = []
        motors = np.array(command.motors, dtype=float)
        # DESIGN FAILURE, a number is not a number. A single bad reading
        # can turn a whole command into nan, and a nan sent to a motor
        # does something unknown. Falling back to plain hover is the
        # safest thing available.
        if not np.all(np.isfinite(motors)):
            self.broken_rules.append("command was not a number")
            motors = np.full(4, BASE_LIFT)
        height = reading.pos_world_m[2]      # world frame, up is positive
        # DESIGN FAILURE, too low. Push lift up whatever the control
        # layer wanted. In the AirSim version this test had the opposite
        # sign, because height there was negative.
        if height < LOW_LIMIT_M:
            motors = motors + 5.0
            self.broken_rules.append("under the low limit")
        # DESIGN FAILURE, too high.
        elif height > HIGH_LIMIT_M:
            motors = motors - 5.0
            self.broken_rules.append("over the high limit")
        # DESIGN FAILURE, drifting out of the allowed circle. The drone
        # is not stopped dead, it is simply not helped any further out.
        flat_from_home = float(np.linalg.norm(
            reading.pos_world_m[:2] - self.home[:2]))
        if flat_from_home > FENCE_M:
            motors = np.full(4, BASE_LIFT)
            self.broken_rules.append("outside the fence")
        # DESIGN FAILURE, controller saturates. Motors cannot spin faster
        # than they can spin, and a negative speed is meaningless here.
        motors = np.clip(motors, 0.0, TOP_MOTOR)
        return Command(motors=motors,
                       camera_down_rad=float(np.clip(command.camera_down_rad,
                                                     -0.2, 1.5)),
                       want_speed_mps=command.want_speed_mps,
                       want_tilt_rad=command.want_tilt_rad,
                       error_m=command.error_m)
# STEP 7 of the loop. ACT.
# Sending the safe command to the machine.
class Motors:
    """Holds the four propeller motors and the gimbal.
    A Webots Motor turns one joint and nothing else. Put into spin mode
    once, it then takes a spin rate in radians a second. Spin becomes
    lift inside the propeller, so lift is never asked for directly.
    The two front and two back propellers spin opposite ways, so their
    twisting effects cancel and the drone does not spin on the spot.
    """
    NAMES = ("front left propeller", "front right propeller",
             "rear left propeller", "rear right propeller")
    TURN_SIGNS = (1.0, -1.0, -1.0, 1.0)   # CONSTANT, which way each spins
    def __init__(self, robot):
        self.props = []
        for name in self.NAMES:
            motor = robot.getDevice(name)
            assert motor is not None, f"no motor named {name}"
            motor.setPosition(float("inf"))   # spin mode, not angle mode
            motor.setVelocity(0.0)
            self.props.append(motor)
        self.gimbal = robot.getDevice("camera pitch")
    def send(self, command):
        """ACT: COMMANDED propeller speeds and gimbal angle go out here."""
        for motor, sign, speed in zip(self.props, self.TURN_SIGNS,
                                      command.motors):
            motor.setVelocity(float(sign * speed))
        if self.gimbal is not None:
            # A gimbal motor is in angle mode, so it takes an angle. The
            # rest of the file talks about tipping DOWN being positive,
            # so the sign is put on here and nowhere else.
            self.gimbal.setPosition(
                CAMERA_DOWN_SIGN * float(command.camera_down_rad))
    def stop(self):
        for motor in self.props:
            motor.setVelocity(0.0)
# STEP 8 of the loop. TELEMETRY.
# Enough to say which layer failed.
@dataclass
class Telemetry:
    """Everything needed to explain a failure afterwards.
    The car's TRUE position is written here and nowhere else. Nothing in
    the control path reads it. That separation is what makes the numbers
    worth anything, because a run that marks its own homework proves
    only that it is consistent with itself.
    Three things are written that the controller does not use at all:
    the raw measure before the filter saw it, the truth, and how long
    the detector took. Without the first two there is no way to tell a
    good estimate from a lucky one, and without the third there is no
    way to know whether the loop was keeping up while it was made.
    """
    rows: list = field(default_factory=list)
    def write(self, time_s, dt, state, reason, saw_it, took, thing_filter,
              plan, command, reading, broken_rules,
              raw_world_m, true_world_m, conf, detect_ms, wall_s, centre_px, on_car):
        nan = float("nan")
        raw = raw_world_m if raw_world_m is not None else (nan, nan, nan)
        true = true_world_m if true_world_m is not None else (nan, nan, nan)
        mid = centre_px if centre_px is not None else (nan, nan)
        self.rows.append([
            time_s, dt, state.value, 1.0 if saw_it else 0.0,
            1.0 if took else 0.0, conf, detect_ms, wall_s,
            reading.pos_world_m[0], reading.pos_world_m[1],
            reading.pos_world_m[2],
            thing_filter.pos[0] if thing_filter else nan,
            thing_filter.pos[1] if thing_filter else nan,
            thing_filter.pos[2] if thing_filter else nan,
            float(np.linalg.norm(thing_filter.speed)) if thing_filter else 0.0,
            thing_filter.doubt if thing_filter else nan,
            raw[0], raw[1], raw[2],
            true[0], true[1], true[2],
            plan.goto_world_m[0], plan.goto_world_m[1], plan.goto_world_m[2],
            float(np.linalg.norm(command.error_m)),
            float(np.mean(command.motors)),
            mid[0], mid[1],
            float(len(broken_rules)), on_car
        ])
        self.last_reason = reason
    def save(self, path="flight_log.csv"):
        if not self.rows:
            print("nothing was logged")
            return
        head = ("time_s,dt_s,state,saw_it,took,conf,detect_ms,wall_s,"
                "me_x_m,me_y_m,me_z_m,"
                "thing_x_m,thing_y_m,thing_z_m,thing_speed_mps,doubt_m,"
                "raw_x_m,raw_y_m,raw_z_m,"
                "true_x_m,true_y_m,true_z_m,"
                "goal_x_m,goal_y_m,goal_z_m,error_m,mean_motor,"
                "centre_u_px,centre_v_px,rules_broken,on_car")
        np.savetxt(path, np.array(self.rows), delimiter=",", header=head,
                   comments="")
        rows = np.array(self.rows)
        seen = float(np.mean(rows[:, 3]) * 100.0)
        print(f"saw the thing on {seen:.0f} percent of steps")
        print(f"log written to {path}")
@dataclass
class Detections:
    """Every box the detector produced, one row each, before the gate.
    A separate file because there are many boxes to a step and the
    flight log has exactly one row per step. Mixing the two would mean
    either throwing boxes away or repeating the whole flight state.
    This is what makes a threshold choosable. The flight log only ever
    records the box that SURVIVED the gate, so its confidences are the
    scores of things already judged to be the car. Reading a threshold
    off that would be choosing a filter from data the filter had
    already filtered.
    """
    rows: list = field(default_factory=list)
    def write(self, time_s, conf, box, on_car, chosen):
        self.rows.append([time_s, conf, box[0], box[1], box[2], box[3],
                          on_car, 1.0 if chosen else 0.0])
    def save(self, path="detections.csv"):
        if not self.rows:
            print("no detections logged")
            return
        head = "time_s,conf,x_px,y_px,w_px,h_px,on_car,chosen"
        np.savetxt(path, np.array(self.rows), delimiter=",", header=head,
                   comments="")
        rows = np.array(self.rows)
        good = float(np.mean(rows[:, 6]) * 100.0)
        print(f"{len(self.rows)} detections, {good:.0f} percent on the car")
        print(f"detections written to {path}")
# THE WHOLE THING. The loop only joins the parts together.
# It is last because every part it uses is defined above it.
class Mission:
    """Runs the loop. Holds no maths of its own, on purpose.
    Anything that needs to be remembered between steps belongs to one
    named owner: the filter owns the guess, the chooser owns the state,
    the controller owns its summed errors, the planner owns the ring
    angle. Nothing here is a global.
    """
    def __init__(self, robot):
        self.robot = robot
        self.step_ms = int(robot.getBasicTimeStep())
        self.dt = self.step_ms / 1000.0     # true dt, not a guess
        self.sensors = Sensors(robot, self.step_ms)
        self.motors = Motors(robot)
        self.eyes = Perception(self.sensors.lens,
                               (self.sensors.width, self.sensors.height))
        self.chooser = StateChooser()
        self.controller = Controller()
        self.telemetry = Telemetry()
        self.detections = Detections()
        self.filter = None
        self.planner = None
        self.safety = None
        self.home_world_m = None
        self.camera_down_rad = 0.0
        self.last_print = -1        # so each moment is printed once
        self.refused = 0            # measures the filter has thrown away in a row
        self.last_box = None        # kept only so the view does not blink
        self.began_wall_s = time.perf_counter()   # for the real time factor
        self.pick_after_s = 8    # seconds of climbing before picking
        # The car node, used ONLY to point the camera before anything has
        # been seen, and to write the truth into the log. It no longer
        # decides WHAT is followed, because the detector does that.
        self.car = robot.getFromDef(CAR_DEF) if hasattr(
            robot, "getFromDef") else None
        if self.car is None:
            print(f"no node with DEF {CAR_DEF}, no aiming and no truth logged")
            
    def _status(self, reading, state, took):
        """One line for a person to read, in named parts.
        EVALUATION ONLY on three of these. true, err_m, slant_m and
        view_deg all come from the simulator's truth, which the control
        path never sees. They are here because a person watching the
        console needs to know whether it is working, and the controller
        cannot tell them that.
        view_deg is the one to watch. Under about 45 the detector is in
        the regime it was trained for. Past 60 a car is a roof, and the
        loss that follows is already decided by the time conf drops.
        """
        me = reading.pos_world_m
        true = self._seed_world_m()
        est = self.filter.pos if self.filter else None
        flat = (float(np.linalg.norm(me[:2] - true[:2]))
                if true is not None else float("nan"))
        err = (float(np.linalg.norm(est - true))
               if est is not None and true is not None else float("nan"))
        slant = (float(np.linalg.norm(me - true))
                 if true is not None else float("nan"))
        view = (math.degrees(math.atan2(me[2] - true[2], max(flat, 0.1)))
                if true is not None else float("nan"))
        # Anything not known yet prints as nan rather than vanishing, so
        # the columns stay in the same place from the first step.
        blank = np.full(3, float("nan"))
        true = blank if true is None else true
        est = blank if est is None else est
        return (
            f"t              = {reading.time_s:.1f}\n"
            f"status         = {state.name}\n"
            f"drone_true_pos = [{me[0]:.1f}, {me[1]:.1f}, {me[2]:.1f}]\n"
            f"car_true_pos   = [{true[0]:.1f}, {true[1]:.1f}, {true[2]:.1f}]\n"
            f"kalman_pred    = [{est[0]:.1f}, {est[1]:.1f}, {est[2]:.1f}]\n"
            f"err_m          = {err:.1f}\n"
            f"slant_m_true        = {slant:.1f}\n"
            f"view_deg       = {view:.0f}\n"
            f"conf           = {self.eyes.last_conf:.2f}\n"
            f"took           = {'yes' if took else 'no'}\n\n"
        )
    def _seed_world_m(self):
        """Where the simulator says the car is, right now.
        This is the one place privileged knowledge enters. It aims the
        camera before the first sighting, and it is written into the log
        as the truth to measure against. What is followed afterwards is
        whatever the detector calls a car.
        """
        if self.car is None:
            return None
        return np.array(self.car.getPosition(), dtype=float)
    def _on_car(self, reading, box):
        """EVALUATION ONLY. Was this box really round the car?
        The truth is projected into the picture and tested against the
        box. Nothing in the control path reads the answer. It exists so
        that a confidence score can be labelled afterwards, which is the
        only way a threshold can be chosen from evidence rather than
        argued about.
        """
        if box is None:
            return float("nan")
        truth = self._seed_world_m()
        if truth is None:
            return float("nan")
        spot = world_to_pixel(truth, reading.pos_world_m,
                              reading.body_to_world, self.camera_down_rad,
                              self.sensors.lens,
                              (self.sensors.width, self.sensors.height))
        if spot is None:
            return 0.0
        inside = (box[0] <= spot[0] <= box[0] + box[2] and
                  box[1] <= spot[1] <= box[1] + box[3])
        return 1.0 if inside else 0.0
    def _fold_in(self, here_world_m):
        """Give the filter a measure, and give in when it keeps refusing.
        JUMP_LIMIT_M throws away a measure far from the guess, which is
        right when a thing gets in the way for a frame or two. It is
        wrong when the GUESS is what went bad, because then every true
        measure is far from it, every true measure is thrown away, and
        the guess can never be argued out of being wrong. The rule that
        was meant to protect the guess ends up protecting it from the
        truth.
        So after enough refusals in a row the eyes are believed over the
        guess, and the guess is built again from what they say.
        """
        if self.filter.update(here_world_m):
            self.refused = 0
            return True
        self.refused += 1
        if self.refused < GIVE_IN_AFTER:
            return False
        self.filter = TargetFilter(here_world_m)
        self.controller.reset()
        self.refused = 0
        print(f"gave in, guess built again at {here_world_m.round(1)}")
        return True
    def _show_view(self, reading, box, state, saw_it):
        """Put the box on the screen, for a person to look at.
        The log can say a box was accepted and a world position came out
        of it. It cannot say the box was round the car, and a box round
        the road beside the car writes down exactly the same numbers.
        The depth picture is shown beside the colour one because that is
        where the box is really drawn: the colour frame only decides what
        the detector was looking at.
        Drawing happens on a copy, so nothing scribbled on the screen can
        ever reach the detector.
        """
        if not SHOW_VIEW:
            return
        picture = reading.frame_bgr.copy()
        # Depth runs from nothing to infinity, and a screen does not, so
        # it is squashed into a fixed near band. Infinity is sky or
        # beyond maxRange, and is shown as black.
        far = np.nan_to_num(reading.depth_m, nan=0.0, posinf=0.0)
        far = (np.clip(far, 0.0, SHOW_FAR_M) / SHOW_FAR_M * 255.0)
        far = cv2.cvtColor(far.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        # Green while the picture is believed, amber while it is not.
        ink = (0, 255, 0) if saw_it else (0, 180, 255)
        if box is not None:
            x, y, w, h = [int(n) for n in box]
            cv2.rectangle(picture, (x, y), (x + w, y + h), ink, 2)
            cv2.rectangle(far, (x, y), (x + w, y + h), ink, 2)
        for one in (picture, far):
            cv2.putText(one, f"{state.name} {self.eyes.last_conf:.2f}",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1)
        cv2.imshow("what the camera sees", picture)
        cv2.imshow("what the depth sees", far)
        cv2.waitKey(1)
    def run(self):
        print("tracker running")
        while self.robot.step(self.step_ms) != -1:
            # SENSE
            reading = self.sensors.read()
            if reading is None:
                continue
            if self.home_world_m is None:
                self.home_world_m = reading.pos_world_m.copy()   # CONSTANT
                print(f"home_world_m: {self.home_world_m}")
                self.planner = Planner(self.home_world_m)
                self.safety = Safety(self.home_world_m)
            now_s = reading.time_s
            saw_it = False
            took = False
            here = None
            box = None
            # ESTIMATE
            if self.filter is not None:
                self.filter.predict(self.dt)
            if self.filter is None:
                if now_s > self.pick_after_s:
                    box, here = self.eyes.look(reading, self.camera_down_rad)
                    if here is not None:
                        self.filter = TargetFilter(here)
                        self.controller.reset()
                        print(f"took hold of a thing at {here.round(1)} "
                              f"at {self.eyes.last_conf:.2f}")
            else:
                # One way of looking, whatever the state. A detector does
                # not need to be told where to search, so there is no
                # separate hunt: losing the thing and finding it again
                # are the same operation.
                box, here = self.eyes.look(reading, self.camera_down_rad,
                                           self.filter.pos, self.filter.doubt)
                if here is not None:
                    took = self._fold_in(here)
                    saw_it = took
                else:
                    # Either nothing was seen, or this step was skipped to
                    # save the detector's time. Neither is news, so the
                    # verdict from the last real look still stands.
                    saw_it = self.eyes.misses < MISS_LIMIT
            # SUPERVISOR
            state = self.chooser.choose(now_s, self.filter is not None,
                                       saw_it,
                                       max(self.eyes.misses, self.refused))
            # PLAN
            plan = self.planner.make(state, reading.pos_world_m, self.filter,
                                     self.dt, reading.yaw_rad,
                                     self._seed_world_m()
                                     if self.filter is None else None)
            # CONTROL
            command = self.controller.compute(plan, reading, self.dt)
            # SAFETY
            safe = self.safety.check(command, reading)
            bucket = int(now_s * 5)      # five lines a second
            if bucket != self.last_print:
                self.last_print = bucket
                print(self._status(reading, state, took), end="")
                print("=" * 45, flush=True)

            # EVALUATION ONLY. Was the box really round the car? The truth
            # is projected into the picture and tested against the box.
            # Nothing in the control path reads this, and the answer only
            # exists to label conf scores afterwards.
            on_car = self._on_car(reading, box)
            # And the same for EVERY box the detector offered, including
            # the ones the gate threw away. Those are the only record of
            # what was rejected and how sure it was, which is what makes
            # DETECT_CONF choosable rather than guessable.
            for one in self.eyes.last_all:
                conf_one, x1, y1, x2, y2 = one
                seen = (x1, y1, x2 - x1, y2 - y1)
                self.detections.write(
                    now_s, conf_one, seen, self._on_car(reading, seen),
                    box is not None and abs(seen[0] - box[0]) < 0.5
                    and abs(seen[1] - box[1]) < 0.5)
            # ACT
            self.motors.send(safe)
            # The angle the gimbal has REACHED, not the one it was told
            # to go to. Everything that turns a pixel into a world point
            # needs the true angle or every position is quietly turned.
            self.camera_down_rad = self.sensors.gimbal_now_rad(
                safe.camera_down_rad)
            # TELEMETRY
            # Where the box sat relative to the middle of the picture. A
            # box near the edge is about to leave it, so this is the
            # early warning that a loss is coming.
            centre_px = None
            if box is not None:
                centre_px = (box[0] + box[2] / 2.0 - self.sensors.width / 2.0,
                             box[1] + box[3] / 2.0 - self.sensors.height / 2.0)
            self.telemetry.write(
                now_s, self.dt, state, self.chooser.reason, saw_it, took,
                self.filter, plan, safe, reading, self.safety.broken_rules,
                here, self._seed_world_m(), self.eyes.last_conf,
                self.eyes.last_ms,
                time.perf_counter() - self.began_wall_s, centre_px, on_car)
            if box is not None:
                self.last_box = box
            elif self.eyes.last_ms > 0:
                self.last_box = None
            self._show_view(reading, self.last_box, state, saw_it)
        self.motors.stop()
        if SHOW_VIEW:
            cv2.destroyAllWindows()
        self.telemetry.save()
        self.detections.save()
def main():
    assert HAVE_WEBOTS, "this file must be run as a Webots controller"
    fingerprint()
    Mission(Supervisor()).run()
if __name__ == "__main__":
    main()
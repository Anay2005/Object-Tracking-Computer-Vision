"""Autonomous car-tracking drone controller for Webots.

Each loop reads sensors, estimates the car position, chooses a flight
state, plans a target position, controls the motors, checks safety, and
logs the result."""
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


# Allow tests to import this file without Webots.
try:
    from controller import Robot, Supervisor
    HAVE_WEBOTS = True
except ImportError:
    Robot = None
    Supervisor = None
    HAVE_WEBOTS = False
# Allow tests to import this file without YOLO.
try:
    from ultralytics import YOLO
    HAVE_YOLO = True
except ImportError:
    YOLO = None
    HAVE_YOLO = False
# Fixed tracking settings.
FOLLOW_BACK_M = 12.0        # metres, flat distance behind the thing
FOLLOW_UP_M = 20.0           # metres, height over the thing
# Car node used for initial aiming and evaluation.
CAR_DEF = "TARGET_CAR"      # DEF name of the car in the scene tree
# YOLO settings.
YOLO_WEIGHTS = "yolov8n.pt"
DETECT_IMGSZ = 640          # smallest tested size that still detected the car
DETECT_CONF = 0.06          # chosen confidence threshold
DETECT_EVERY = 4            # steps between looks
CAR_CLASSES = (2, 7)        # COCO car and truck
# Display settings.
SHOW_VIEW = True
SHOW_FAR_M = 50.0           # metres, the depth shown as full white
# Command limits.
TOP_SPEED_MPS = 8.0       # metres a second, world frame
TOP_CLIMB_MPS = 2.0         # metres a second, up is positive
TOP_TILT_RAD = 0.10         # radians, about 20 degrees
TOP_TURN_RAD_S = 1.2        # radians a second
TURN_FIRST_RAD = 0.35       # about 20 degrees; turn before moving
# Safe flight limits.
LOW_LIMIT_M = 3.0           # metres, never go under this
HIGH_LIMIT_M = 60.0         # metres, never go over this
FENCE_M = 150.0             # metres, flat distance from the start point
# Rules for missed detections and recovery.
MISS_LIMIT = 5              # bad frames in a row before we say it is hidden
GUESS_SECONDS = 6.0         # seconds of guessing before we start looking
SEARCH_SECONDS = 30.0       # seconds of looking before we go home
JUMP_LIMIT_M = 10.0         # reject measurements farther than this
GATE_MIN_PX = 40.0          # smallest search gate, in pixels
GIVE_IN_AFTER = 15          # rebuild after this many rejected measurements
# Kalman noise settings.
MOVE_NOISE_POS = 0.5
MOVE_NOISE_SPEED = 3.0
MEASURE_NOISE_M = 0.8
# Motor-control gains.
BASE_LIFT = 71.0            # propeller speed that roughly holds height
LIFT_OFFSET = 0.6
LIFT_GAIN = 3.0
LIFT_DAMP = 0.3           # how hard a climb or sink is resisted
ROLL_GAIN = 5.0
PITCH_GAIN = 3.0
ROLL_CMD_GAIN = ROLL_GAIN   # use the same gain for requested roll
PITCH_CMD_GAIN = PITCH_GAIN
YAW_GAIN = 0.5
YAW_DAMP = 0.0              # rate damping on the nose
TOP_MOTOR = 576.0           # radians a second, highest propeller speed
# Motor and gimbal direction signs.
PITCH_SIGN = 1.0           # positive pitch moves the drone forward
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
    """Names the main flight states."""
    STARTING = auto()    # climbing, no thing picked yet
    FOLLOWING = auto()   # the picture is good every frame
    GUESSING_NEXT_POS = auto()  # hidden, so flying on the guess instead
    SEARCHING = auto()   # the guess is old, going round the last place
    GOING_HOME = auto()  # giving up, flying back to the start
# Step 1: read sensors.
@dataclass
class Reading:
    """Stores all sensor readings from one simulation step."""
    frame_bgr: np.ndarray          # camera image in BGR
    depth_m: np.ndarray            # depth image in metres
    pos_world_m: np.ndarray        # drone position in world coordinates
    body_to_world: np.ndarray      # rotation from body to world
    yaw_rad: float                 # yaw in world coordinates
    roll_rad: float                # roll in body coordinates
    pitch_rad: float               # pitch in body coordinates
    turn_rates: np.ndarray         # turn rates in radians per second
    time_s: float                  # simulation time in seconds
class Sensors:
    """Finds the Webots sensors and reads them each step."""
    def __init__(self, robot, step_ms):
        self.robot = robot
        self.step_ms = step_ms
        self.camera = self._find("Camera")
        self.depth = self._find("RangeFinder")
        self.gps = self._find("GPS")
        self.imu = self._find("InertialUnit")
        self.gyro = self._find("Gyro")
        # Use the measured gimbal angle, not only the requested angle.
        self.gimbal_sensor = robot.getDevice("camera pitch sensor")
        # Stop at startup if required sensors are missing.
        assert self.camera is not None, "no Camera on this robot"
        assert self.gps is not None, "no GPS on this robot"
        assert self.imu is not None, "no InertialUnit on this robot"
        for part in (self.camera, self.depth, self.gps, self.imu, self.gyro,
                     self.gimbal_sensor):
            if part is not None:
                part.enable(step_ms)
        self.width = self.camera.getWidth()
        self.height = self.camera.getHeight()
        # Camera values stay fixed during the flight.
        self.lens = lens_from_camera(self.camera.getFov(),
                                     self.width, self.height)
        # Convert the camera field of view into pixel focal length.
        self.focal_px = (self.width / 2.0) / math.tan(self.camera.getFov() / 2.0)
        self.has_depth = self.depth is not None
    def _find(self, kind):
        for i in range(self.robot.getNumberOfDevices()):
            part = self.robot.getDeviceByIndex(i)
            if type(part).__name__ == kind:
                return part
        return None
    def read(self):
        """Read the camera, depth, position, attitude, and turn rates."""
        raw = self.camera.getImage()
        if raw is None:
            return None
        # Webots gives BGRA pixels; OpenCV uses the first three BGR channels.
        frame = np.frombuffer(raw, np.uint8).reshape(
            self.height, self.width, 4)[:, :, :3].copy()
        if self.has_depth:
            depth = np.array(self.depth.getRangeImage(), np.float32).reshape(
                self.depth.getHeight(), self.depth.getWidth())
        else:
            depth = np.full((self.height, self.width), np.inf, np.float32)
        # Read the drone's world position.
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
        """Return the measured gimbal angle, or the requested angle if no sensor exists."""
        if self.gimbal_sensor is None:
            return asked_for_rad
        return CAMERA_DOWN_SIGN * float(self.gimbal_sensor.getValue())
class Perception:
    """Run YOLO and turn an accepted car box into a world position."""
    def __init__(self, lens, size):
        self.lens = lens          # fixed during the flight
        self.size = size          # image width and height
        assert HAVE_YOLO, "ultralytics is not installed for this python"
        self.model = YOLO(YOLO_WEIGHTS)   # loaded once
        self.misses = 0
        self.since_look = 0       # steps since the detector last ran
        self.last_conf = 0.0      # saved for the log
        self.last_ms = 0.0        # detector time in milliseconds
        # Save every YOLO box for later evaluation.
        self.last_all = []

    def _pick(self, boxes, reading, cam_pitch_rad, guess_pos_world, doubt_m):
        """Choose the YOLO box nearest the predicted image position."""
        if guess_pos_world is None:
            return max(boxes, key=lambda one: float(one.conf))
        # Project the Kalman prediction into the image.
        spot = world_to_pixel(guess_pos_world, reading.pos_world_m,
                              reading.body_to_world, cam_pitch_rad,
                              self.lens, self.size)
        if spot is None:
            return max(boxes, key=lambda one: float(one.conf))
        far = float(np.linalg.norm(guess_pos_world - reading.pos_world_m))
        # Convert position uncertainty from metres to pixels.
        gate = max(GATE_MIN_PX, doubt_m * self.lens[0] / max(far, 1.0))
        def off(one):
            x1, y1, x2, y2 = [float(n) for n in one.xyxy[0]]
            return math.hypot((x1 + x2) / 2.0 - spot[0],
                              (y1 + y2) / 2.0 - spot[1])
        near = min(boxes, key=off)
        return near if off(near) <= gate else None


    def look(self, reading, cam_pitch_rad, guess_pos_world=None, doubt_m=0.0):
        """Run YOLO when due and return the chosen box and world position."""
        # Skip YOLO on some steps; Kalman predicts between runs.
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
        # Save all detections before gating.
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
        # One accepted detection clears the miss count.
        self.misses = 0
        depth = depth_in_box(reading.depth_m, box)
        if depth is None:
            return box, None
        # Convert the accepted pixel and depth into a world position.
        u = box[0] + box[2] / 2.0
        v = box[1] + box[3] / 2.0
        here = pixel_to_world(u, v, depth, reading.pos_world_m,
                              reading.body_to_world, cam_pitch_rad, self.lens)
        return box, here


# Step 2: estimate the car's position and speed.
class TargetFilter:
    """Estimate the car's world position and speed with a constant-velocity Kalman filter."""
    def __init__(self, first_pos_world):
        self.guess = np.hstack([first_pos_world, np.zeros(3)]).astype(float)
        # The first sighting gives position, but not speed.
        self.spread = np.diag([2.0] * 3 + [25.0] * 3)
        self.watch = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.measure_noise = np.eye(3) * MEASURE_NOISE_M
    def predict(self, dt):
        """Move the estimate forward by dt and increase its uncertainty."""
        step = np.eye(6)
        step[:3, 3:] = np.eye(3) * dt
        grow = np.diag([MOVE_NOISE_POS * dt] * 3 + [MOVE_NOISE_SPEED * dt] * 3)
        self.guess = step @ self.guess
        self.spread = step @ self.spread @ step.T + grow
    def update(self, measured_pos_world):
        """Correct the estimate with a measured world position."""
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
        """Return the estimated car position in world coordinates."""
        return self.guess[:3]
    @property
    def speed(self):
        """Return the estimated car speed in world coordinates."""
        return self.guess[3:]
    @property
    def doubt(self):
        """Return one number that describes position uncertainty in metres."""
        return math.sqrt(float(np.trace(self.spread[:3, :3])))
# Step 3: choose the flight state.
class StateChooser:
    """Choose the current flight state."""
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
        """Choose a state from tracking status and missed detections."""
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
# Step 4: choose the drone's target position.
@dataclass
class Plan:
    """Stores the target position, heading, gimbal angle, and car speed."""
    goto_world_m: np.ndarray     # target world position
    face_rad: float              # target heading
    camera_down_rad: float       # target gimbal angle
    lead_speed_mps: np.ndarray   # estimated car speed
class Planner:
    """Turn the current state and car estimate into a flight target."""
    def __init__(self, home_world_m):
        self.home = np.asarray(home_world_m, dtype=float)   # CONSTANT
        self.ring_angle_rad = 0.0
    @staticmethod
    def _camera_down(drone_pos, thing_pos):
        """Calculate the gimbal angle needed to point at the car."""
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
            # Search around the last estimated car position.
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
        # During startup, climb and point toward the expected car position.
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
# Step 5: turn the target position into motor speeds.
class Pid:
    """Simple PID controller with output and integral limits."""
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
    """Stores motor and gimbal commands before safety checks."""
    motors: np.ndarray           # four propeller speeds
    camera_down_rad: float       # gimbal angle
    want_speed_mps: np.ndarray   # wanted speed in world coordinates
    want_tilt_rad: tuple         # wanted roll and pitch
    error_m: np.ndarray          # target position minus drone position
class Controller:
    """Turn a target position into four propeller speeds."""
    def __init__(self):
        self.east = Pid(0.9, 0.02, 0.25, TOP_SPEED_MPS)
        self.north = Pid(0.9, 0.02, 0.25, TOP_SPEED_MPS)
        self.up = Pid(0.9, 0.02, 0.20, TOP_CLIMB_MPS)
        self.last_pos_world = None
        self.own_speed_mps = np.zeros(3)   # estimated drone speed
    def guess_own_speed(self, pos_world, dt):
        """Estimate drone speed from recent position readings."""
        if self.last_pos_world is None or dt <= 1e-6:
            self.last_pos_world = pos_world.copy()
            return self.own_speed_mps
        raw = (pos_world - self.last_pos_world) / dt
        self.own_speed_mps = 0.7 * self.own_speed_mps + 0.3 * raw
        self.last_pos_world = pos_world.copy()
        return self.own_speed_mps
    def compute(self, plan, reading, dt):
        """Calculate the motor and gimbal commands for this step."""
        pos = reading.pos_world_m
        # Position error becomes wanted speed. Add car speed to reduce lag.
        gap = plan.goto_world_m - pos
        want_speed = np.array([
            plan.lead_speed_mps[0] + self.east.step(gap[0], pos[0], dt),
            plan.lead_speed_mps[1] + self.north.step(gap[1], pos[1], dt),
            plan.lead_speed_mps[2] + self.up.step(gap[2], pos[2], dt),
        ])
        fast = float(np.linalg.norm(want_speed[:2]))
        if fast > TOP_SPEED_MPS:
            want_speed[:2] *= TOP_SPEED_MPS / fast
        # Speed error becomes roll and pitch commands.
        now_speed = self.guess_own_speed(pos, dt)
        c, s = math.cos(reading.yaw_rad), math.sin(reading.yaw_rad)
        to_body = np.array([[c, s], [-s, c]])
        want_body = to_body @ want_speed[:2]
        now_body = to_body @ now_speed[:2]
        want_pitch = PITCH_SIGN * float(np.clip(
            0.12 * (want_body[0] - now_body[0]), -TOP_TILT_RAD, TOP_TILT_RAD))
        want_roll = ROLL_SIGN * float(np.clip(
            0.12 * (want_body[1] - now_body[1]), -TOP_TILT_RAD, TOP_TILT_RAD))
        # Roll, pitch, yaw, and height commands become motor speeds.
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
        
        # Mix the control values into four motor speeds.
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
# Step 6: check the command before sending it.
class Safety:
    """Check each command before it reaches the motors."""
    def __init__(self, home_world_m):
        self.home = np.asarray(home_world_m, dtype=float)   # CONSTANT
        self.broken_rules = []
    def check(self, command, reading):
        """Return a safe version of the requested command."""
        self.broken_rules = []
        motors = np.array(command.motors, dtype=float)
        # Replace invalid motor values with hover speed.
        if not np.all(np.isfinite(motors)):
            self.broken_rules.append("command was not a number")
            motors = np.full(4, BASE_LIFT)
        height = reading.pos_world_m[2]      # height in world coordinates
        # Add lift when the drone is too low.
        if height < LOW_LIMIT_M:
            motors = motors + 5.0
            self.broken_rules.append("under the low limit")
        # Reduce lift when the drone is too high.
        elif height > HIGH_LIMIT_M:
            motors = motors - 5.0
            self.broken_rules.append("over the high limit")
        # Stop helping the drone move farther outside the fence.
        flat_from_home = float(np.linalg.norm(
            reading.pos_world_m[:2] - self.home[:2]))
        if flat_from_home > FENCE_M:
            motors = np.full(4, BASE_LIFT)
            self.broken_rules.append("outside the fence")
        # Keep motor speeds inside their physical limits.
        motors = np.clip(motors, 0.0, TOP_MOTOR)
        return Command(motors=motors,
                       camera_down_rad=float(np.clip(command.camera_down_rad,
                                                     -0.2, 1.5)),
                       want_speed_mps=command.want_speed_mps,
                       want_tilt_rad=command.want_tilt_rad,
                       error_m=command.error_m)
# Step 7: send the safe command to the motors.
class Motors:
    """Send propeller speeds and the gimbal angle to Webots."""
    NAMES = ("front left propeller", "front right propeller",
             "rear left propeller", "rear right propeller")
    TURN_SIGNS = (1.0, -1.0, -1.0, 1.0)   # spin direction of each propeller
    def __init__(self, robot):
        self.props = []
        for name in self.NAMES:
            motor = robot.getDevice(name)
            assert motor is not None, f"no motor named {name}"
            motor.setPosition(float("inf"))   # spin continuously
            motor.setVelocity(0.0)
            self.props.append(motor)
        self.gimbal = robot.getDevice("camera pitch")
    def send(self, command):
        """Send one safe command to the motors."""
        for motor, sign, speed in zip(self.props, self.TURN_SIGNS,
                                      command.motors):
            motor.setVelocity(float(sign * speed))
        if self.gimbal is not None:
            # Apply the gimbal sign only when sending the command.
            self.gimbal.setPosition(
                CAMERA_DOWN_SIGN * float(command.camera_down_rad))
    def stop(self):
        for motor in self.props:
            motor.setVelocity(0.0)
# Step 8: record data for later analysis.
@dataclass
class Telemetry:
    """Store one row of flight data for each simulation step."""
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
    """Store every YOLO box before the gate removes any boxes."""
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
# Main mission loop.
class Mission:
    """Connect sensing, estimation, planning, control, safety, and logging."""
    def __init__(self, robot):
        self.robot = robot
        self.step_ms = int(robot.getBasicTimeStep())
        self.dt = self.step_ms / 1000.0     # real simulation step time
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
        self.last_print = -1        # print each time once
        self.refused = 0            # rejected measurements in a row
        self.last_box = None        # keep the last box on screen
        self.began_wall_s = time.perf_counter()   # used to measure real-time speed
        self.pick_after_s = 8    # climb before first detection
        # Use the true car node only for initial aiming and evaluation.
        self.car = robot.getFromDef(CAR_DEF) if hasattr(
            robot, "getFromDef") else None
        if self.car is None:
            print(f"no node with DEF {CAR_DEF}, no aiming and no truth logged")
            
    def _status(self, reading, state, took):
        """Build a readable status message for the console."""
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
        # Print nan for values that are not available yet.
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
        """Read the true car position for initial aiming and evaluation only."""
        if self.car is None:
            return None
        return np.array(self.car.getPosition(), dtype=float)
    def _on_car(self, reading, box):
        """Check whether a box contains the true car for evaluation only."""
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
        """Update the filter, or rebuild it after many rejected measurements."""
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
        """Show the colour and depth images with the current box."""
        if not SHOW_VIEW:
            return
        picture = reading.frame_bgr.copy()
        # Scale depth values into a visible image.
        far = np.nan_to_num(reading.depth_m, nan=0.0, posinf=0.0)
        far = (np.clip(far, 0.0, SHOW_FAR_M) / SHOW_FAR_M * 255.0)
        far = cv2.cvtColor(far.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        # Green means accepted; amber means not accepted.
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
            # Read sensors.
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
            # Predict and update the car estimate.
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
                # Use the same detector for tracking and reacquisition.
                box, here = self.eyes.look(reading, self.camera_down_rad,
                                           self.filter.pos, self.filter.doubt)
                if here is not None:
                    took = self._fold_in(here)
                    saw_it = took
                else:
                    # A skipped detector step is not a new miss.
                    saw_it = self.eyes.misses < MISS_LIMIT
            # Choose the flight state.
            state = self.chooser.choose(now_s, self.filter is not None,
                                       saw_it,
                                       max(self.eyes.misses, self.refused))
            # Build the target flight plan.
            plan = self.planner.make(state, reading.pos_world_m, self.filter,
                                     self.dt, reading.yaw_rad,
                                     self._seed_world_m()
                                     if self.filter is None else None)
            # Compute motor commands.
            command = self.controller.compute(plan, reading, self.dt)
            # Apply safety checks.
            safe = self.safety.check(command, reading)
            bucket = int(now_s * 5)      # print five times per second
            if bucket != self.last_print:
                self.last_print = bucket
                print(self._status(reading, state, took), end="")
                print("=" * 45, flush=True)

            # Evaluation only: check whether the chosen box contains the true car.
            on_car = self._on_car(reading, box)
            # Save every YOLO box, including rejected boxes.
            for one in self.eyes.last_all:
                conf_one, x1, y1, x2, y2 = one
                seen = (x1, y1, x2 - x1, y2 - y1)
                self.detections.write(
                    now_s, conf_one, seen, self._on_car(reading, seen),
                    box is not None and abs(seen[0] - box[0]) < 0.5
                    and abs(seen[1] - box[1]) < 0.5)
            # Send commands to the motors.
            self.motors.send(safe)
            # Read the gimbal's actual angle.
            self.camera_down_rad = self.sensors.gimbal_now_rad(
                safe.camera_down_rad)
            # Log where the box sits in the image.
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

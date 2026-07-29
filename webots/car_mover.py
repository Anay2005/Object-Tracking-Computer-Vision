"""Moves the target car in a circle, for the drone tracker to follow.

WHY A SUPERVISOR AND NOT A DRIVER
    TeslaModel3Simple is scenery: a mesh with no wheels and no motors,
    so it cannot be driven. A supervisor can write its position field
    directly instead. The wheels will not turn, which costs nothing for
    a vision test, and the motion is exactly repeatable, which is worth
    a lot while the tracker is still being debugged.

WHERE THE NUMBERS COME FROM
    Three constraints have to hold at once.

    Speed. The drone flies a LARGER circle than the car, further out by
    FOLLOW_BACK_M, so it must travel faster than the car just to hold
    station. At RADIUS 15 the drone orbits at about 27, so it needs
    1.8x the car's speed. TOP_SPEED_MPS is 8, so 3.5 keeps the drone
    near 6.3 and leaves it room to correct.

    Starting distance. In STARTING the planner asks for a level gimbal,
    and the camera sees only about 14 degrees either side of the
    horizon. At 8 m up, anything closer than 8 / tan(14 deg), about
    32 m, falls below the bottom of the frame. So the car must START
    far away, not near, or _first_look will never see it.

    Direction. The drone starts at yaw near 3.03 rad, facing along
    minus x, so the whole circle sits at negative x, in front of it.
"""
import math
from controller import Supervisor

CAR_DEF = "TARGET_CAR"      # the DEF name given to the Tesla
CENTRE_X = -52.0            # metres, world frame
CENTRE_Y = 1.0
RADIUS = 35.0               # metres
SPEED = 3.5                 # metres a second along the circle
# CONSTANT: which way the car model faces in its own frame. Nearly every
# Webots vehicle points along plus x, so the heading is the tangent
# angle. Kept on its own line because it cannot be known without looking
# at it once, the same way PITCH_SIGN could not.
HEADING_OFFSET = math.pi / 2.0


def main():
    robot = Supervisor()
    step_ms = int(robot.getBasicTimeStep())

    car = robot.getFromDef(CAR_DEF)
    assert car is not None, f"no node with DEF {CAR_DEF}"
    where = car.getField("translation")
    facing = car.getField("rotation")

    # Keep whatever height the car already sits at, so it stays on the
    # ground without anyone having to read the number off the tree.
    ground_z = where.getSFVec3f()[2]
    print(f"car found, holding z = {ground_z:.3f}")

    turn_rate = SPEED / RADIUS      # radians a second round the circle
    print(f"circle centre ({CENTRE_X}, {CENTRE_Y}), radius {RADIUS} m, "
          f"{SPEED} m/s, one lap every "
          f"{2 * math.pi / turn_rate:.0f} s")

    said_at_s = -1.0
    while robot.step(step_ms) != -1:
        now_s = robot.getTime()
        angle = turn_rate * now_s
        x = CENTRE_X + RADIUS * math.cos(angle)
        y = CENTRE_Y + RADIUS * math.sin(angle)
        where.setSFVec3f([x, y, ground_z])
        # Nose along the direction of travel. World is ENU, so a turn
        # about z is a heading.
        facing.setSFRotation([0.0, 0.0, 1.0, angle + HEADING_OFFSET])
        # A moved body that still has physics fights the solver. Zeroing
        # it every step keeps the car quiet whether or not its physics
        # field was emptied.
        car.resetPhysics()

        # if now_s - said_at_s >= 2.0:
            # said_at_s = now_s
            # print(f"t={now_s:5.1f}  car at ({x:6.1f}, {y:5.1f})")


if __name__ == "__main__":
    main()
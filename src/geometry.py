"""Frames, the camera model, and reading a distance out of a depth picture.

Everything in this file is a pure function. Nothing here remembers
anything between calls, nothing here needs Webots, and nothing here
knows what a drone is. That is why it can be pulled out on its own and
checked without a simulator.

THE FOUR FRAMES
    world   Webots ENU. x is East, y is North, z is Up. Metres.
            Height is positive z. This is the opposite of AirSim, where
            height was negative z.
    body    Webots FLU. x is Forward, y is Left, z is Up. Metres.
            Note y is LEFT, where AirSim had it right.
    camera  Same three directions as body, but turned down by the
            gimbal pitch. x is depth away from the lens.
    image   u is the pixel column, growing to the right. v is the pixel
            row, growing down. Pixels.
            Because camera y is left and camera z is up, u grows against
            camera y and v grows against camera z. Every place this file
            crosses between camera and image, the sign is flipped.

Tested in test_drone_tracker.py, classes TestGeometry and TestDepth.
"""

import math

import numpy as np


def wrap_angle(angle_rad):
    """Put an angle into the range minus pi to pi.

    Needed so a turn of 350 degrees is seen as a turn of minus 10, and
    the drone takes the short way round.
    """
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi


def quat_to_matrix(q_xyzw):
    """FRAME CHANGE: body to world.

    MEASURED input. Webots gives the quaternion in the order x, y, z, w,
    which is not the order most books use, so it is unpacked by name.
    """
    x, y, z, w = q_xyzw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_from_matrix(body_to_world):
    """Which way the nose points, in the world frame. Radians."""
    return math.atan2(body_to_world[1, 0], body_to_world[0, 0])


def pitch_matrix(pitch_rad):
    """FRAME CHANGE: camera to body.

    The gimbal turns the camera about the body y axis, which points
    left. A positive angle means the camera looks down.
    """
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]])


def pixel_to_world(u, v, depth_m, drone_pos_world, body_to_world,
                   cam_pitch_rad, lens):
    """FRAME CHANGE: image to camera to body to world.

    The camera is taken as a simple small hole camera. A ray through
    pixel u, v at depth d along the lens axis sits off that axis by
    (u minus cx) times d over fx to the side, and (v minus cy) times d
    over fy up or down.

    The two minus signs are the whole reason this function exists: in
    the camera frame y points LEFT while u grows RIGHT, and z points UP
    while v grows DOWN.
    """
    fx, fy, cx, cy = lens
    in_camera = np.array([depth_m,
                          -(u - cx) * depth_m / fx,
                          -(v - cy) * depth_m / fy])
    in_body = pitch_matrix(cam_pitch_rad) @ in_camera
    return drone_pos_world + body_to_world @ in_body


def world_to_pixel(point_world, drone_pos_world, body_to_world,
                   cam_pitch_rad, lens, size):
    """FRAME CHANGE: world to body to camera to image.

    The other way round from the function over this one. Gives None when
    the point is behind the lens or past the edge of the picture,
    because then there is no true pixel for it. Returning None instead
    of a made up pixel is what stops the search looking in a false place.
    """
    fx, fy, cx, cy = lens
    width, height = size
    in_body = body_to_world.T @ (point_world - drone_pos_world)
    in_camera = pitch_matrix(cam_pitch_rad).T @ in_body
    if in_camera[0] < 0.5:
        return None
    u = cx - fx * in_camera[1] / in_camera[0]
    v = cy - fy * in_camera[2] / in_camera[0]
    if 0 <= u < width and 0 <= v < height:
        return (u, v)
    return None


def lens_from_camera(fov_rad, width, height):
    """Work out fx, fy, cx, cy from what Webots reports.

    MEASURED input. Webots gives the sideways angle of view. Pixels are
    square, so the up and down focal length is the same number. This
    replaces the fixed 320 that the AirSim version had, and stays right
    if the camera is changed.
    """
    fx = (width / 2.0) / math.tan(fov_rad / 2.0)
    return (fx, fx, width / 2.0, height / 2.0)


def depth_in_box(depth_image, box, near_m=0.5, far_m=200.0, lean_pc=30.0):
    """MEASURED: one distance for the box, in metres, along the lens axis.

    Only the middle third of the box is read, because the edges of a box
    very often sit on the ground far behind the thing. The middle value
    is taken rather than the average, so a few very wrong readings do
    not pull the answer.

    DESIGN FAILURE, sensor gives nothing: returns None when too few good
    readings are left. Saying nothing is safer than making a number up.
    Covered by test_drone_tracker.py, class TestDepth.
    """
    x, y, w, h = [int(n) for n in box]
    patch = depth_image[max(0, y + h // 3): y + 2 * h // 3,
                        max(0, x + w // 3): x + 2 * w // 3]
    patch = patch[np.isfinite(patch)]
    patch = patch[(patch > near_m) & (patch < far_m)]
    if patch.size < 5:
        return None
    return float(np.percentile(patch, lean_pc))
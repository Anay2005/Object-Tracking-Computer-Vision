"""Geometry helpers used by the drone tracker.

The functions convert points between world, body, camera, and image
coordinates. They do not store state and can be tested without Webots.

Frames:
    world   x east, y north, z up
    body    x forward, y left, z up
    camera  body frame turned by the gimbal
    image   u right, v down"""

import math

import numpy as np


def wrap_angle(angle_rad):
    """Keep an angle between -pi and pi."""
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi


def quat_to_matrix(q_xyzw):
    """Convert a Webots quaternion into a body-to-world rotation matrix."""
    x, y, z, w = q_xyzw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_from_matrix(body_to_world):
    """Read the drone's yaw from a body-to-world rotation matrix."""
    return math.atan2(body_to_world[1, 0], body_to_world[0, 0])


def pitch_matrix(pitch_rad):
    """Return the camera-to-body rotation for the gimbal pitch."""
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]])


def pixel_to_world(u, v, depth_m, drone_pos_world, body_to_world,
                   cam_pitch_rad, lens):
    """Convert one image pixel and its depth into a world position."""
    fx, fy, cx, cy = lens
    in_camera = np.array([depth_m,
                          -(u - cx) * depth_m / fx,
                          -(v - cy) * depth_m / fy])
    in_body = pitch_matrix(cam_pitch_rad) @ in_camera
    return drone_pos_world + body_to_world @ in_body


def world_to_pixel(point_world, drone_pos_world, body_to_world,
                   cam_pitch_rad, lens, size):
    """Project a world point into the image, or return None when it is not visible."""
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
    """Calculate focal length and image centre from the camera field of view."""
    fx = (width / 2.0) / math.tan(fov_rad / 2.0)
    return (fx, fx, width / 2.0, height / 2.0)


def depth_in_box(depth_image, box, near_m=0.5, far_m=200.0, lean_pc=30.0):
    """Read a reliable depth value from the middle of a detection box."""
    x, y, w, h = [int(n) for n in box]
    patch = depth_image[max(0, y + h // 3): y + 2 * h // 3,
                        max(0, x + w // 3): x + 2 * w // 3]
    patch = patch[np.isfinite(patch)]
    patch = patch[(patch > near_m) & (patch < far_m)]
    if patch.size < 5:
        return None
    return float(np.percentile(patch, lean_pc))

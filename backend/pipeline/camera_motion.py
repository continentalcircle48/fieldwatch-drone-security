import math

import cv2
import numpy as np

WORK_WIDTH = 640


def prepare(image):
    scale = WORK_WIDTH / image.shape[1]
    small = cv2.resize(image, (WORK_WIDTH, max(2, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale


def estimate(previous, current):
    """Similarity transform mapping the previous frame onto the current one; RANSAC keeps the static background dominant."""
    orb = cv2.ORB_create(1500)
    first, first_descriptors = orb.detectAndCompute(previous, None)
    second, second_descriptors = orb.detectAndCompute(current, None)
    if first_descriptors is None or second_descriptors is None or len(first) < 20 or len(second) < 20:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(first_descriptors, second_descriptors)
    if len(matches) < 20:
        return None
    source = np.float32([first[match.queryIdx].pt for match in matches])
    target = np.float32([second[match.trainIdx].pt for match in matches])
    matrix, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if matrix is None or inliers is None or int(inliers.sum()) < 15:
        return None
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    return {"dx": float(matrix[0, 2]), "dy": float(matrix[1, 2]), "scale": scale, "matrix": matrix,
            "rotation_deg": math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])), "inliers": int(inliers.sum())}


def full_resolution_warp(motion, work_scale):
    """2x3 similarity mapping full-resolution pixels in the previous frame to the current frame (None if unknown)."""
    if motion is None:
        return None
    matrix = motion["matrix"]
    return [[float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2]) / work_scale],
            [float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2]) / work_scale]]


def expected_position(warp, point):
    """Where a static scene point at `point` in the previous frame should appear in the current one."""
    return (warp[0][0] * point[0] + warp[0][1] * point[1] + warp[0][2],
            warp[1][0] * point[0] + warp[1][1] * point[1] + warp[1][2])


def describe(motion, seconds, width=WORK_WIDTH):
    """Plain-language camera state; scene shift is the negative of camera translation in image terms."""
    if motion is None:
        return "unknown (too few stable features)", None
    shift = math.hypot(motion["dx"], motion["dy"]) / width / seconds
    zoom = (motion["scale"] - 1) / seconds
    yaw = motion["rotation_deg"] / seconds
    parts = []
    if shift >= 0.01:
        horizontal = "right" if motion["dx"] < 0 else "left"
        vertical = "forward" if motion["dy"] > 0 else "backward"
        direction = horizontal if abs(motion["dx"]) >= 2 * abs(motion["dy"]) else vertical if abs(motion["dy"]) >= 2 * abs(motion["dx"]) else f"{vertical}-{horizontal}"
        parts.append(f"moving {direction} {shift * 100:.0f}% of frame/s")
    if abs(zoom) >= 0.01:
        parts.append(f"{'descending or approaching' if zoom > 0 else 'climbing or receding'} ({zoom * 100:+.0f}% scale/s)")
    if abs(yaw) >= 0.5:
        parts.append(f"yawing {'clockwise' if yaw > 0 else 'counter-clockwise'} {abs(yaw):.1f} deg/s")
    state = "hovering" if not parts else ", ".join(parts)
    return state, {"shift_frame_per_s": round(shift, 4), "zoom_per_s": round(zoom, 4), "yaw_deg_per_s": round(yaw, 2)}

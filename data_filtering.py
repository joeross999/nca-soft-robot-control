import numpy as np
import gymnasium as gym
from evogym import get_full_connectivity


def set_if_not_exists(matrix, row, col, value):
    if matrix[row, col] == -1:
        matrix[row, col] = value
        return True
    return False


def get_corner_indices(body):
    corners = np.zeros(np.array(body.shape) + 1)
    filled_indices = np.where(body > 0)
    index_matrix = np.full(corners.shape, -1)
    count = 0
    for row, col in zip(filled_indices[0], filled_indices[1]):
        if set_if_not_exists(index_matrix, row, col, count):
            count += 1
        if set_if_not_exists(index_matrix, row, col + 1, count):
            count += 1
        if set_if_not_exists(index_matrix, row + 1, col, count):
            count += 1
        if set_if_not_exists(index_matrix, row + 1, col + 1, count):
            count += 1
    return index_matrix


def indices_per_voxel(corners, body):
    row, col = np.where(body > 0)
    tl = corners[row, col]
    tr = corners[row, col + 1]
    bl = corners[row + 1, col]
    br = corners[row + 1, col + 1]
    indices_per_voxel = np.stack([tl, tr, bl, br], axis=1)
    return indices_per_voxel


def positions_velocities_at_time_per_voxel(base, time, voxel_indices, voxel_count):
    robot_pos = base.object_pos_at_time(time, "robot")
    robot_vel = base.object_vel_at_time(time, "robot")
    robot_pos_per_voxel = robot_pos[:, voxel_indices]
    robot_vel_per_voxel = robot_vel[:, voxel_indices]
    com_per_voxel = np.mean(robot_pos_per_voxel, axis=2)
    relative_pos_per_voxel = robot_pos_per_voxel - com_per_voxel[:, :, None]
    return np.concatenate(
        [
            relative_pos_per_voxel.transpose(1, 0, 2).reshape(voxel_count, 8),
            robot_vel_per_voxel.transpose(1, 0, 2).reshape(voxel_count, 8),
        ],
        axis=1,
    )


def get_state(
    base, time, voxel_indices, voxel_count, encodings, robot_vel, robot_orientation
):
    per_voxel = positions_velocities_at_time_per_voxel(base, time, voxel_indices, voxel_count)
    data = np.concatenate(
        [
            per_voxel,
            encodings,
            np.tile(robot_vel, (voxel_count, 1)),
            np.tile(robot_orientation, (voxel_count, 1)),
        ],
        axis=1,
    )
    return data


def robot_encoding(body):
    flattened = body.flatten()
    flattened = flattened[flattened > 0]
    encoding = np.eye(4)
    encoded = encoding[flattened - 1]
    return encoded


def flat_to_space(data, body_filter):
    shape = (data.shape[1], body_filter.shape[0], body_filter.shape[1])
    empty = np.zeros(shape, dtype=np.float32)
    empty[:, body_filter] = data.T
    return empty


def space_to_flat(data, body_filter):
    return data[:, body_filter].T


if __name__ == "__main__":
    ROBOT_BODY = np.array(
        [
            [4, 4, 0, 0, 0],
            [2, 1, 3, 0, 0],
            [3, 3, 2, 4, 0],
            [2, 0, 3, 3, 0],
            [1, 0, 0, 0, 0],
        ]
    )
    ROBOT_CONNECTIONS = get_full_connectivity(ROBOT_BODY)
    env = gym.make("Walker-v0", body=ROBOT_BODY, connections=ROBOT_CONNECTIONS)

    print("ROBOT BODY")
    print(ROBOT_BODY)
    print("ROBOT CONNECTIONS")
    print(ROBOT_CONNECTIONS)
    print("Robot encoding")
    print(robot_encoding(ROBOT_BODY))
    env.reset()
    count = 0
    while False:
        count += 1
        if count > 3:
            break

        base = env.unwrapped
        time = base.get_time()
        robot_pos = base.object_pos_at_time(time, "robot")
        robot_vel = base.object_vel_at_time(time, "robot")
        print(f"Robot position shape: {robot_pos.shape}")
        print(f"Robot velocity shape: {robot_vel.shape}")
        print(f"Robot position: {robot_pos}")
        print(f"Robot velocity: {robot_vel}")
        corners = get_corner_indices(ROBOT_BODY)
        print(f"Corner indices: {get_corner_indices}")

        voxel_indices = indices_per_voxel(corners, ROBOT_BODY)
        pos_per_voxel, vel_per_voxel = positions_velocities_at_time_per_voxel(
            base, time, voxel_indices
        )
        robot_pos_at_time = base.object_pos_at_time(time, "robot")
        print(f"Robot position at time shape: {robot_pos_at_time}")
        print(f"Positions at time: {pos_per_voxel}")
        print(f"Robot velocity at time: {vel_per_voxel}")
        print(f"Positions at time shape: {pos_per_voxel.shape}")
        print(f"Robot velocity at time shape: {vel_per_voxel.shape}")

        com_vel = base.get_vel_com_obs("robot")  # (2,) — COM x,y velocity
        ort = base.get_ort_obs("robot")  # (1,) — orientation in radians
        print(f"Orientation shape: {ort.shape}")
        print(f"Orientation: {ort}")
        print(f"COM velocity shape: {com_vel.shape}")
        print(f"COM velocity: {com_vel}")

        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Observation shape: {obs.shape}")
        print(f"Observation: {obs}")
        print(info)

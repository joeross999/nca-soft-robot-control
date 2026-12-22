import torch
import numpy as np
from data_filtering import positions_velocities_at_time_per_voxel

def flat_to_space(data, body_filter):
    shape = (data.shape[0], data.shape[2], body_filter.shape[0], body_filter.shape[1])
    empty = torch.zeros(shape, dtype=torch.float32)
    empty[:, :, body_filter] = data.transpose(1, 2)
    return empty

def get_state(base, time, voxel_indices, voxel_count, encodings, robot_vel, robot_orientation):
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
    return torch.tensor(data, dtype=torch.float32).unsqueeze(0)

def space_to_flat(data, body_filter):
    return data[:, :, body_filter].transpose(1, 2)
    
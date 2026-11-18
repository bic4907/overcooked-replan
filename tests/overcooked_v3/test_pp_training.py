import numpy as np

from baselines.Population.pp_overcooked_v3 import member_index


def test_every_seat_has_one_member_for_every_pairing():
    num_envs, size = 8, 4
    for shift in range(size):
        idx = np.asarray(member_index(num_envs, size, shift))
        assert idx.shape == (size, 2 * num_envs // size)
        assert sorted(idx.reshape(-1).tolist()) == list(range(2 * num_envs))


def test_seat_one_of_a_group_is_the_shifted_member():
    num_envs, size, group = 8, 4, 2
    for shift in range(size):
        idx = np.asarray(member_index(num_envs, size, shift))
        for k in range(size):
            # member k's seat-1 envs are those whose seat 0 is member (k - shift) % size
            seat1_envs = idx[k, group:] - num_envs
            assert set(seat1_envs.tolist()) == set(idx[(k - shift) % size, :group].tolist())

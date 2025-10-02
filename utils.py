import torch
import numpy as np
from ml.articulate.math import euler_convert_np
import json
from ml.config import Dof_opensim, Dof_nimble
import matplotlib.pyplot as plt


def test_plt_ik(ik_out, ik_true, label='osim', file_name='test_ik.png'):
    # input shape: [N, 24]
    fig_ik, ax_ik = plt.subplots(9, 3, figsize=(15, 8), sharex=True, tight_layout=True)
    for i in range(8):
        for j in range(3):
            ax_ik[i, j].plot(ik_out[:, i*3+j], label='predicted')
            ax_ik[i, j].plot(ik_true[:, i*3+j], label='true')
            if label == 'osim':
                ax_ik[i, j].set_title(f'{Dof_opensim[i*3+j]}')
            else:
                ax_ik[i, j].set_title(f'{Dof_nimble[i*3+j]}')
    plt.legend()
    plt.savefig(file_name, bbox_inches='tight')
    plt.close()
    return

def set_pose(id_robot, q):
    r"""
    Set the robot configuration.
    """
    p.resetJointStatesMultiDof(id_robot, list(range(1, p.getNumJoints(id_robot))), q[6:].reshape(-1, 1))
    glb_rot = p.getQuaternionFromEuler(euler_convert_np(q[3:6], 'zyx', 'xyz')[[2, 1, 0]])
    p.resetBasePositionAndOrientation(id_robot, q[:3], glb_rot)

def normalize_and_concat(glb_acc, glb_rot):
    # acc: torch tensor in [N, L, 7, 3]
    # rot: torch tensor in [N, L, 7, 3, 3]
    acc = torch.einsum('nbij, nbjk -> nbik', torch.cat((glb_acc[:, :, :1], glb_acc[:, :, 1:] - glb_acc[:, :, :1]), dim=2), glb_rot[:, :, -1])
    ori = torch.cat((glb_rot[:, :, :1], glb_rot[:, :, :1].transpose(3, 4).matmul(glb_rot[:, :, 1:])), dim=2)
    data = torch.cat((acc.flatten(2), ori.flatten(2)), dim=2)
    return data


def read_debug_param_values_from_json(file_path: str):
    r"""
    Read debug parameter values from a json file.

    :return: A dict for all debug parameters.
    """
    with open(file_path, 'r') as f:
        result = {param['name']: param['value'] for param in json.load(f)}
    return result


if __name__ == '__main__':
    a = torch.rand(1, 7, 3)
    b = torch.rand(1, 7, 3, 3)
    print(normalize_and_concat(a, b).shape)
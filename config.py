import enum
import os 
dir_path = os.path.dirname(os.path.realpath(__file__))

config = {
    'subj_list': ['GYB', 'LZH', 'XWT', 'YBC', 'ZYX', 'ZSX', 'HZY', 'LWY', "LYE", 'QY', 'HHY', 'PJY', 'WJJ', 'ZXY', 'CQY', 'CWQ', 'XC', 'DY', 'LJZ'],
    'train_ratio': 1.0,
    'amass_path': f'{dir_path}/data/amass_transform.h5',
    'data_path': f'{dir_path}/data/acl_apr22_points.h5',
    'ckpt_path': f'{dir_path}/ckpt/',
    'log_path': f'{dir_path}/log/',
    'fig_path': f'{dir_path}/fig/',
    'bsp_path': f'{dir_path}/data/bsp_pred2.h5',
    'depth_path': f'{dir_path}/data/points.h5',
    'val_freq': 10,
    'fig_save_freq': 20,
    'train_save_freq': 300,
    'ik_ckpt_prefix': f'{dir_path}/ckpt/pl_ik_model_',
    'ik_exp_name': 'transform',
    'ik_ckpt_epoch': 499,
    'ikf_ckpt_prefix': f'{dir_path}/ckpt/pl_ikf_model_',
    'ikf_exp_name': 'sota',
    'ikf_ckpt_epoch': 99,
    'id_ckpt_prefix': f'{dir_path}/ckpt/pl_id_model_',
    'id_exp_name': 'ortho',
    'id_ckpt_epoch': 99,
    'acl_base_model': f'{dir_path}/data/ACL_base_model_full.osim',
    'lr': 1e-3,
    'ik_lr': 1e-3,
    'ft_lr': 5e-4,
    'id_lr': 5e-4,
    'train_batch_size': 256,
    'val_batch_size': 32,
    'fine_tune_epoch': 100,
    'epochs': 80,
    'device': 'cuda',
    'log_on': True,
    'inference_save_file': f'{dir_path}/data/inference_imwut_major_temp.h5',
}

default_moment_of_inertia_list_for_nimble = [
    [0.1028, 0.087099999999999997, 0.0579, 0, 0, 0], # pelvis
    [0.13389999999999999, 0.035099999999999999, 0.14119999999999999, 0, 0, 0], # femur_r
    [0.0504, 0.0051000000000000004, 0.0511, 0, 0, 0], # tibia_r
    [0.001, 0.001, 0.001, 0, 0, 0], # talus_r
    [0.0014, 0.0038999999999999998, 0.0041000000000000003, 0, 0, 0], # calcn_r
    [0.0001, 0.00020000000000000001, 0.001, 0, 0, 0], # toes_r
    [0.13389999999999999, 0.035099999999999999, 0.14119999999999999, 0, 0, 0], # femur_l
    [0.0504, 0.0051000000000000004, 0.0511, 0, 0, 0], # tibia_l
    [0.001, 0.001, 0.001, 0, 0, 0], # talus_l
    [0.0014, 0.0038999999999999998, 0.0041000000000000003, 0, 0, 0], # calcn_l
    [0.0001, 0.00020000000000000001, 0.001, 0, 0, 0], # toes_l
    [1.4744999999999999, 0.75549999999999995, 1.4314, 0, 0, 0], # torso
    [0.011946, 0.0041209999999999997, 0.013409000000000001, 0, 0, 0],
    [0.0029619999999999998, 0.00061799999999999995, 0.0032130000000000001, 0, 0, 0],
    [0.0029619999999999998, 0.00061799999999999995, 0.0032130000000000001, 0, 0, 0],
    [0.000892, 0.00054699999999999996, 0.00134, 0, 0, 0],
    [0.011946, 0.0041209999999999997, 0.013409000000000001, 0, 0, 0],
    [0.0029619999999999998, 0.00061799999999999995, 0.0032130000000000001, 0, 0, 0],
    [0.0029619999999999998, 0.00061799999999999995, 0.0032130000000000001, 0, 0, 0],
    [0.000892, 0.00054699999999999996, 0.00134, 0, 0, 0],
]


Dof_nimble = [
    'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz', 'hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r', 'knee_angle_r', 'knee_add_r', 'knee_rot_r', 'ankle_angle_r', 'subtalar_angle_r', 'mtp_angle_r', 'hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l', 'knee_angle_l', 'knee_add_l', 'knee_rot_l', 'ankle_angle_l', 'subtalar_angle_l', 'mtp_angle_l', 
]

Dof_opensim = ['pelvis_tx', 'pelvis_ty', 'pelvis_tz', 'pelvis_tilt', 'pelvis_list',  'pelvis_rotation', 'hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r', 'hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l', 'knee_angle_r', 'knee_add_r', 'knee_rot_r', 'knee_angle_l', 'knee_add_l', 'knee_rot_l', 'ankle_angle_r', 'subtalar_angle_r', 'mtp_angle_r', 'ankle_angle_l', 'subtalar_angle_l', 'mtp_angle_l']

Dof_l = [
    'hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l', 'knee_angle_l', 'knee_add_l', 'knee_rot_l', 'ankle_angle_l', 'subtalar_angle_l', 'mtp_angle_l'
]

Dof_r = [
    'hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r', 'knee_angle_r', 'knee_add_r', 'knee_rot_r', 'ankle_angle_r', 'subtalar_angle_r', 'mtp_angle_r'
]
Dof_common = [
    'pelvis_tx', 'pelvis_ty', 'pelvis_tz', 'pelvis_tilt', 'pelvis_list',  'pelvis_rotation', 
]

index_dof_r = [Dof_opensim.index(i) for i in Dof_r]
index_dof_l = [Dof_opensim.index(i) for i in Dof_l]
index_dof_common = [Dof_opensim.index(i) for i in Dof_common]

osim_to_nimble = [Dof_nimble.index(i) for i in Dof_opensim]
nimble_to_osim = [Dof_opensim.index(i) for i in Dof_nimble]
leaf_idx = [Dof_opensim.index(i) for i in ['ankle_angle_r', 'subtalar_angle_r', 'mtp_angle_r', 'ankle_angle_l', 'subtalar_angle_l', 'mtp_angle_l']]
full_idx = [Dof_opensim.index(i) for i in ['hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r', 'hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l', 'knee_angle_r', 'knee_add_r', 'knee_rot_r', 'knee_angle_l', 'knee_add_l', 'knee_rot_l', 'ankle_angle_r', 'subtalar_angle_r', 'mtp_angle_r', 'ankle_angle_l', 'subtalar_angle_l', 'mtp_angle_l']]


BH = {
    'DY': 1.62,
    'GYB': 1.82,
    'HHY': 1.65,
    'HZY': 1.73,
    'LJZ': 1.81,
    'LWY': 1.63,
    'LYE': 1.58,
    'QY': 1.72,
    'XWT': 1.73,
    'YBC': 1.87,
    'YBCOLD': 1.87,
    'ZYX': 1.78,
    'ZSX': 1.89,
    'LZH': 1.75,
    'PYHC': 1.80,
    'WJJ': 1.73,
    'WJJOLD': 1.73,
    'XC': 1.78,
    'ZXYOLD': 1.68,
    'ZXY': 1.64,
    'PJY': 1.73,
    'CQY': 1.58,
    'CWQ': 1.68,
}
BW = {
    'DY': 49,
    'GYB': 80,
    'HHY': 58,
    'HZY': 67,
    'LJZ': 68,
    'LWY': 46,
    'LYE': 52,
    'QY': 70,
    'XWT': 60,
    'YBC': 65,
    'YBCOLD': 65,
    'ZYX': 77,
    'ZSX': 67,
    'LZH': 55,
    'PYHC': 70,
    'WJJ': 60,
    'WJJOLD': 60,
    'XC': 70,
    'ZXY': 60,
    'ZXYOLD': 60,
    'PJY': 70,
    'CQY': 63,
    'CWQ': 42,
}

if __name__ == '__main__':
    print(dir_path)

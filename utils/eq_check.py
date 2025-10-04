import torch
import copy
import numpy as np

def equivariance_check(model, train_loader):
    # Step 1: Generate a random quaternion
    rand = torch.randn(4, dtype=torch.float32)
    rand = torch.randn(4, dtype=torch.float32)
    rand = torch.randn(4, dtype=torch.float32)

    rand = rand / torch.norm(rand)

    q0, q1, q2, q3 = rand

    # Step 2: Convert quaternion to rotation matrix
    ## Remember that when using the 8 forward, we cannot compare directly every time.
    # We can only compare the final result of the density
    rotation_matrix = torch.tensor([
        [1 - 2 * (q2 ** 2 + q3 ** 2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 ** 2 + q3 ** 2), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q2 ** 2)]
    ], device=model.device, dtype=torch.float32)
    translation = torch.randn(3, device=model.device, dtype=torch.float32)*5
    sample_inv = next(iter(train_loader))
    sample_rot = copy.deepcopy(sample_inv)
    sample_trans = copy.deepcopy(sample_inv)
    checks = [True, True, True]
    ground_truth = sample_trans[0][0]
    ground_truth = ground_truth.to(torch.float32)
    print(f"Molecule: {sample_trans[0][-4].symbols}")
    eps = torch.finfo(torch.float32).eps  # Machine epsilon for float32
    if checks[0]:
        with torch.no_grad():
            pred_base, fgx_eq = model.eq_check_prediction(sample_rot, r_mat=rotation_matrix, inversion=False)
            fgx_eq_z = torch.zeros_like(fgx_eq)
            fgx_eq_z[:, :, :] = fgx_eq[:, :, :]
            mask = torch.max(torch.abs(fgx_eq), torch.abs(pred_base)) > eps
            eq_diff_machine_precision = torch.mean(torch.abs(fgx_eq_z - pred_base)[mask] / torch.min(torch.abs(fgx_eq_z) + eps, torch.abs(pred_base) + eps)[mask])
            eq_diff_machine_precision = eq_diff_machine_precision.cpu().numpy()
            error_rot = torch.sum(torch.abs(fgx_eq_z - ground_truth)).cpu().numpy()
    if checks[1]:
        with torch.no_grad():
            pred_base, fgx_trans = model.eq_check_prediction(sample_trans, r_mat=None, inversion=False,translation=translation)
            fgx_trans_z = torch.zeros_like(fgx_trans)
            fgx_trans_z[:, :, :] = fgx_trans[:, :, :]
            mask = torch.max(torch.abs(fgx_trans_z), torch.abs(pred_base)) > eps
            trans_diff_machine_precision = torch.mean(torch.abs(fgx_trans_z - pred_base)[mask] / torch.min(torch.abs(fgx_trans_z) + eps, torch.abs(pred_base) + eps)[mask])
            trans_diff_machine_precision = trans_diff_machine_precision.cpu().numpy()
            error_trans = torch.sum(torch.abs(fgx_trans_z - ground_truth)).cpu().numpy()

    if checks[2]:
        with torch.no_grad():
            pred_base, fgx_inv = model.eq_check_prediction(sample_inv, r_mat=None, inversion=True)
            fgx_inv_z = torch.zeros_like(fgx_inv)
            fgx_inv_z[:, :, :] = fgx_inv[:, :, :]
            mask = torch.min(torch.abs(fgx_inv_z), torch.abs(pred_base)) > eps
            inv_diff_machine_precision = torch.mean(torch.abs(fgx_inv_z - pred_base)[mask] / torch.min(torch.abs(fgx_inv_z) + eps, torch.abs(pred_base) + eps)[mask])
            inv_diff_machine_precision = inv_diff_machine_precision.cpu().numpy()
            error_inv = torch.sum(torch.abs(fgx_inv_z - ground_truth)).cpu().numpy()
            error_base = torch.sum(torch.abs(pred_base - ground_truth)).cpu().numpy()

    print("________________________________________________________________________")
    print("Equivariance Check:")
    print("________________________________________________________________________")
    print(f"Rotation difference is {np.round(eq_diff_machine_precision.item(),4)} with summed error {np.round(error_rot.item(),2)}")
    print(f"Translation difference is {np.round(trans_diff_machine_precision.item(),4)} with summed error {np.round(error_trans.item(),2)}")
    print(f"Inversion difference is {np.round(inv_diff_machine_precision.item(),4)} with summed error {np.round(error_inv.item(), 2)}")
    print(f"Base summed error is {np.round(error_base.item(), 2)}")
    eq = eq_diff_machine_precision < 1e-3
    inv = inv_diff_machine_precision < 1e-3
    trans_eq = trans_diff_machine_precision < 1e-3
    return (inv and eq and trans_eq)
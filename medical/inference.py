import math

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from medical.eccv_io import read_sample


def test_single_case_ab(net_a, net_b, image, stride_xy, stride_z, patch_size, num_classes):
    image = image[np.newaxis]
    _, dd, ww, hh = image.shape

    image = image.transpose(0, 3, 2, 1)
    patch_size = (patch_size[2], patch_size[1], patch_size[0])
    _, ww, hh, dd = image.shape

    sx = math.ceil((ww - patch_size[0]) / stride_xy) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_xy) + 1
    sz = math.ceil((dd - patch_size[2]) / stride_z) + 1

    score_map = np.zeros((num_classes,) + image.shape[1:4], dtype=np.float32)
    cnt = np.zeros(image.shape[1:4], dtype=np.float32)

    for x in range(sx):
        xs = min(stride_xy * x, ww - patch_size[0])
        for y in range(sy):
            ys = min(stride_xy * y, hh - patch_size[1])
            for z in range(sz):
                zs = min(stride_z * z, dd - patch_size[2])
                test_patch = image[
                    :, xs:xs + patch_size[0], ys:ys + patch_size[1], zs:zs + patch_size[2]
                ]
                test_patch = np.expand_dims(test_patch, axis=0).astype(np.float32)
                test_patch = torch.from_numpy(test_patch).cuda()
                test_patch = test_patch.transpose(2, 4)
                with torch.no_grad():
                    logits = (net_a(test_patch) + net_b(test_patch)) / 2.0
                    probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
                probs = probs.transpose(0, 3, 2, 1)
                score_map[
                    :, xs:xs + patch_size[0], ys:ys + patch_size[1], zs:zs + patch_size[2]
                ] += probs
                cnt[
                    xs:xs + patch_size[0], ys:ys + patch_size[1], zs:zs + patch_size[2]
                ] += 1

    score_map = score_map / np.expand_dims(cnt, axis=0)
    score_map = score_map.transpose(0, 3, 2, 1)
    label_map = np.argmax(score_map, axis=0)
    return label_map, score_map


def test_all_case_ab(
    net_a,
    net_b,
    ids_list,
    task,
    num_classes,
    patch_size,
    stride_xy,
    stride_z,
    data_dir=None,
):
    preds = {}
    for data_id in tqdm(ids_list, desc='inference'):
        image, _ = read_sample(data_id, task, data_dir=data_dir)
        pred, _ = test_single_case_ab(
            net_a,
            net_b,
            image,
            stride_xy,
            stride_z,
            patch_size,
            num_classes=num_classes,
        )
        preds[data_id] = pred.astype(np.int8)
    return preds

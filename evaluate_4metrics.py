"""Evaluate DSC / ASD / HD95 / NSD (sliding-window, A+B ensemble)."""
import argparse
import os

import numpy as np
import torch
from medpy import metric
from scipy.ndimage import binary_erosion, distance_transform_edt

from medical.config import Config
from medical.eccv_io import read_split_lines
from medical.inference import test_all_case_ab
from medical.models.vnet import VNet
from medical.utils import maybe_mkdir

CLASS_NAMES = {
    'synapse': [
        'Aorta', 'Gallbladder', 'Spleen', 'Left Kidney', 'Right Kidney',
        'Liver', 'Stomach', 'Pancreas', 'Duodenum',
        'Portal Vein', 'Vena Cava', 'Left Adrenal', 'Right Adrenal',
    ],
    'amos': [
        'Spleen', 'Right Kidney', 'Left Kidney', 'Gallbladder', 'Esophagus',
        'Liver', 'Stomach', 'Aorta', 'IVC', 'Pancreas',
        'Right Adrenal', 'Left Adrenal', 'Duodenum', 'Bladder', 'Prostate/Uterus',
    ],
}


def surface_distances(pred, label):
    pred = pred.astype(bool)
    label = label.astype(bool)
    pred_surf = pred ^ binary_erosion(pred, iterations=1)
    label_surf = label ^ binary_erosion(label, iterations=1)
    dt_label = distance_transform_edt(~label)
    dt_pred = distance_transform_edt(~pred)
    d_p2l = dt_label[pred_surf].astype(np.float32)
    d_l2p = dt_pred[label_surf].astype(np.float32)
    return d_p2l, d_l2p


def nsd(pred, label, tau):
    if pred.sum() == 0 and label.sum() == 0:
        return 100.0
    if pred.sum() == 0 or label.sum() == 0:
        return 0.0
    d_p2l, d_l2p = surface_distances(pred, label)
    if len(d_p2l) == 0 and len(d_l2p) == 0:
        return 100.0
    n = np.sum(d_p2l <= tau) + np.sum(d_l2p <= tau)
    d = len(d_p2l) + len(d_l2p)
    return float(n) / float(d) * 100.0


def metrics_one_class(pred_i, label_i, tau):
    p = pred_i.astype(bool)
    l = label_i.astype(bool)
    if not p.any() and not l.any():
        return 100.0, 0.0, 100.0, 0.0
    if not p.any() or not l.any():
        return 0.0, 128.0, 0.0, 128.0
    dc = metric.binary.dc(p, l) * 100
    hd = metric.binary.hd95(p, l)
    asd_ = metric.binary.asd(p, l)
    nsd_ = nsd(p, l, tau)
    return float(dc), float(hd), float(nsd_), float(asd_)


def load_models(ckpt_path, config, device):
    model_a = VNet(
        n_channels=config.num_channels,
        n_classes=config.num_cls,
        n_filters=config.n_filters,
        normalization='batchnorm',
        has_dropout=False,
    ).to(device)
    model_b = VNet(
        n_channels=config.num_channels,
        n_classes=config.num_cls,
        n_filters=config.n_filters,
        normalization='batchnorm',
        has_dropout=False,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model_a.load_state_dict(ckpt['A'])
    model_b.load_state_dict(ckpt['B'])
    model_a.eval()
    model_b.eval()
    return model_a, model_b


def evaluate_predictions(preds, ids_list, data_dir, test_cls, nsd_tau):
    n_cls = len(test_cls)
    values = np.zeros((len(ids_list), n_cls, 4), dtype=np.float64)

    for idx, data_id in enumerate(ids_list):
        label = np.load(os.path.join(data_dir, f'{data_id}_label.npy')).astype(np.int8)
        pred = preds[data_id]
        for ci, cls in enumerate(test_cls):
            values[idx, ci] = metrics_one_class(pred == cls, label == cls, nsd_tau)

    return values


def write_results(values, out_path, class_names):
    n_cls = values.shape[1]
    cls_mean = values.mean(0)

    with open(out_path, 'w', encoding='utf-8') as fw:
        header = f"{'Class':<20} {'DSC':>7} {'HD95':>7} {'NSD':>7} {'ASD':>7}"
        fw.write(header + '\n')
        fw.write('-' * 50 + '\n')
        print(header)
        print('-' * 50)

        for ci, cname in enumerate(class_names[:n_cls]):
            row = (
                f'{cname:<20} {cls_mean[ci, 0]:>7.1f} {cls_mean[ci, 1]:>7.1f}'
                f' {cls_mean[ci, 2]:>7.1f} {cls_mean[ci, 3]:>7.1f}'
            )
            print(row)
            fw.write(row + '\n')

        fw.write('-' * 50 + '\n')
        summary = (
            f'Mean  DSC={cls_mean[:, 0].mean():.2f}  HD95={cls_mean[:, 1].mean():.2f}'
            f'  NSD={cls_mean[:, 2].mean():.2f}  ASD={cls_mean[:, 3].mean():.2f}'
        )
        print(summary)
        fw.write(summary + '\n')

    return cls_mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='synapse', choices=['synapse', 'amos'])
    parser.add_argument('--exp', type=str, default=None)
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--out', type=str, default='logs')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--stride_xy', type=int, default=32)
    parser.add_argument('--stride_z', type=int, default=16)
    parser.add_argument('--nsd_tau', type=float, default=2.0)
    parser.add_argument('--skip_inference', action='store_true',
                        help='reuse saved npy predictions if present')
    args = parser.parse_args()

    if args.exp is None:
        args.exp = (
            'Task_synapse_20p/adsh/seed0' if args.task == 'synapse'
            else 'Task_amos_5p/adsh/seed0'
        )

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    config = Config(args.task)
    ids_list = read_split_lines(args.split, args.task)
    test_cls = list(range(1, config.num_cls))
    class_names = CLASS_NAMES[args.task]

    exp_dir = os.path.join(args.out, args.exp)
    ckpt_path = args.ckpt or os.path.join(exp_dir, 'ckpts/best_model.pth')
    pred_dir = os.path.join(exp_dir, 'predictions_AB')
    maybe_mkdir(pred_dir)

    preds = {}
    missing = []
    if args.skip_inference:
        for data_id in ids_list:
            pred_path = os.path.join(pred_dir, f'{data_id}_pred.npy')
            if os.path.isfile(pred_path):
                preds[data_id] = np.load(pred_path)
            else:
                missing.append(data_id)

    if not args.skip_inference or missing:
        run_ids = ids_list if not args.skip_inference else missing
        model_a, model_b = load_models(ckpt_path, config, device)
        new_preds = test_all_case_ab(
            model_a,
            model_b,
            run_ids,
            task=args.task,
            num_classes=config.num_cls,
            patch_size=config.patch_size,
            stride_xy=args.stride_xy,
            stride_z=args.stride_z,
            data_dir=config.data_dir,
        )
        for data_id, pred in new_preds.items():
            np.save(os.path.join(pred_dir, f'{data_id}_pred.npy'), pred)
            preds[data_id] = pred

    values = evaluate_predictions(
        preds, ids_list, config.data_dir, test_cls, args.nsd_tau
    )
    out_path = os.path.join(exp_dir, 'evaluation_4metrics.txt')
    cls_mean = write_results(values, out_path, class_names)
    print(f'\nSaved -> {out_path}')
    return cls_mean


if __name__ == '__main__':
    main()

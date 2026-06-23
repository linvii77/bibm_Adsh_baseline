import argparse
import logging
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm

from medical.config import Config
from medical.data_loaders import ECCV_SSL
from medical.loss import (
    ClassDependent_WeightedCrossEntropyLoss,
    DC_and_CE_loss,
    RobustCrossEntropyLoss,
    SoftDiceLoss,
)
from medical.models.vnet import VNet
from medical.transforms import CenterCrop, RandomCrop, RandomFlip_LR, RandomFlip_UD, ToTensor
from medical.utils import (
    fetch_data,
    get_lr,
    kaiming_normal_init_weight,
    maybe_mkdir,
    poly_lr,
    print_func,
    seed_worker,
    xavier_normal_init_weight,
)


parser = argparse.ArgumentParser(description='AdSH medical segmentation on ECCV data')
parser.add_argument('--task', type=str, default='synapse', choices=['synapse', 'amos'])
parser.add_argument('--exp', type=str, default='Task_synapse_20p/adsh/fold1')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('-sl', '--split_labeled', type=str, default='labeled_20p')
parser.add_argument('-su', '--split_unlabeled', type=str, default='unlabeled_20p')
parser.add_argument('-se', '--split_eval', type=str, default=None,
                    help='defaults to val for synapse, eval for amos')
parser.add_argument('-ep', '--max_epoch', type=int, default=300)
parser.add_argument('--sup_loss', type=str, default='w_ce+dice')
parser.add_argument('--cps_loss', type=str, default='wce')
parser.add_argument('--batch_size', type=int, default=2)
parser.add_argument('--num_workers', type=int, default=2)
parser.add_argument('--base_lr', type=float, default=3e-2)
parser.add_argument('-g', '--gpu', type=str, default='0')
parser.add_argument('-w', '--cps_w', type=float, default=0.1)
parser.add_argument('-r', '--cps_rampup', action='store_true', default=True)
parser.add_argument('--consistency_rampup', type=float, default=None)
parser.add_argument('--mixed_precision', action='store_true', default=True)
parser.add_argument('--out', type=str, default='logs')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu


def sigmoid_rampup(current, rampup_length):
    if rampup_length == 0:
        return 1.0
    current = np.clip(current, 0.0, rampup_length)
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))


def get_current_consistency_weight(epoch):
    if args.cps_rampup:
        rampup = args.consistency_rampup or args.max_epoch
        return args.cps_w * sigmoid_rampup(epoch, rampup)
    return args.cps_w


def make_loss_function(name, weight=None):
    if name == 'ce':
        return RobustCrossEntropyLoss()
    if name == 'wce':
        return RobustCrossEntropyLoss(weight=weight)
    if name == 'ce+dice':
        return DC_and_CE_loss()
    if name == 'wce+dice':
        return DC_and_CE_loss(w_ce=weight)
    if name == 'w_ce+dice':
        return DC_and_CE_loss(w_dc=weight, w_ce=weight)
    raise ValueError(name)


def make_loader(split, repeat=None, is_training=True, unlabeled=False):
    if is_training:
        dst = ECCV_SSL(
            task=args.task,
            split=split,
            repeat=repeat,
            unlabeled=unlabeled,
            num_cls=config.num_cls,
            transform=transforms.Compose([
                RandomCrop(config.patch_size, args.task),
                RandomFlip_LR(),
                RandomFlip_UD(),
                ToTensor(),
            ]),
        )
        return DataLoader(
            dst,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            drop_last=True,
        ), len(dst)

    dst = ECCV_SSL(
        task=args.task,
        split=split,
        is_val=True,
        num_cls=config.num_cls,
        transform=transforms.Compose([
            CenterCrop(config.patch_size, args.task),
            ToTensor(),
        ]),
    )
    return DataLoader(dst, batch_size=1, pin_memory=True)


def make_model_all():
    model = VNet(
        n_channels=config.num_channels,
        n_classes=config.num_cls,
        n_filters=config.n_filters,
        normalization='batchnorm',
        has_dropout=True,
    ).cuda()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.base_lr,
        momentum=0.9,
        weight_decay=3e-5,
        nesterov=True,
    )
    return model, optimizer


class ADSH:
    def __init__(self, num_cls, thresh_major=0.9, tot_iter=0):
        self.num_cls = num_cls
        self.thresh_major = thresh_major
        patch = config.patch_size
        self.scores = torch.zeros(
            tot_iter, num_cls, patch[0], patch[1], patch[2]
        ).float().cuda()
        self.cur_iter = 0
        self.tot_iter = tot_iter
        self.thresholds = torch.zeros(num_cls).float().cuda()

    def cal_weight(self, pseudo_label):
        onehot_shape = pseudo_label.shape
        pseudo_label = torch.argmax(pseudo_label.detach(), dim=1, keepdim=True).long()
        weight = np.zeros(config.num_cls)
        for i in range(onehot_shape[0]):
            label = pseudo_label[i].data.cpu().numpy().reshape(-1)
            tmp, _ = np.histogram(label, bins=range(config.num_cls + 1))
            weight += tmp
        weight = torch.FloatTensor(weight).cuda()
        majority_cls = torch.argmax(weight, keepdim=True)
        return weight, majority_cls

    def get_thresholds(self, output):
        bsz = output.shape[0]
        if self.cur_iter < self.tot_iter - 1:
            self.scores[self.cur_iter:self.cur_iter + bsz] = F.softmax(
                output.detach(), dim=1
            )
            self.cur_iter += bsz
            return self.thresholds

        b, c = self.scores.shape[0], self.scores.shape[1]
        scores = self.scores.view(b, c, -1)
        voxel_num, majority_cls = self.cal_weight(scores)
        score_major = scores[:, majority_cls].squeeze()
        scores_thresh = torch.where(
            score_major > self.thresh_major,
            torch.ones_like(score_major),
            torch.zeros_like(score_major),
        )
        rho = (torch.sum(scores_thresh) + 1e-8) / (voxel_num[majority_cls] + 1e-8)
        scores_list = [scores[t] for t in range(scores.shape[0])]
        scores_stack = torch.cat(scores_list, dim=-1)

        for i in range(self.num_cls):
            sort_scores, _ = torch.sort(scores_stack[i], dim=0, descending=True)
            idx = int(rho * voxel_num[i])
            idx = min(max(idx, 0), sort_scores.shape[0] - 1)
            self.thresholds[i] = sort_scores[idx]
        self.cur_iter = 0
        return self.thresholds

    def cal_sampling_mask(self, output, thresholds):
        confidence_map = F.softmax(output.detach(), dim=1)
        sample_map = torch.zeros_like(output).float()
        for idx in range(config.num_cls):
            sample_map[:, idx] = (confidence_map[:, idx] > thresholds[idx]) * 1.0
        return sample_map


if __name__ == '__main__':
    config = Config(args.task)
    if args.split_eval is None:
        args.split_eval = config.eval_split

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    snapshot_path = os.path.join(args.out, args.exp)
    maybe_mkdir(snapshot_path)
    maybe_mkdir(os.path.join(snapshot_path, 'ckpts'))

    writer = SummaryWriter(os.path.join(snapshot_path, 'tensorboard'))
    logging.basicConfig(
        filename=os.path.join(snapshot_path, 'train.log'),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(f'ECCV root: {config.eccv_root}')
    if args.task == 'synapse':
        logging.info(f'Synapse data: {config.data_dir}')
        logging.info(f'Synapse splits: {config.split_dir}')
    logging.info(f'patch size: {config.patch_size}')

    unlabeled_loader, u_len = make_loader(args.split_unlabeled, unlabeled=True)
    labeled_loader, _ = make_loader(
        args.split_labeled, repeat=len(unlabeled_loader.dataset)
    )
    eval_loader = make_loader(args.split_eval, is_training=False)

    logging.info(f'{len(labeled_loader)} iterations per epoch (labeled)')
    logging.info(f'{len(unlabeled_loader)} iterations per epoch (unlabeled)')

    model_A, optimizer_A = make_model_all()
    model_B, optimizer_B = make_model_all()
    model_A = kaiming_normal_init_weight(model_A)
    model_B = xavier_normal_init_weight(model_B)

    loss_func = make_loss_function(args.sup_loss)
    if args.cps_loss == 'wce':
        cps_loss_func = ClassDependent_WeightedCrossEntropyLoss()
    else:
        raise ValueError(args.cps_loss)

    adsh_A = ADSH(num_cls=config.num_cls, thresh_major=0.9, tot_iter=max(1, u_len // 4))
    adsh_B = ADSH(num_cls=config.num_cls, thresh_major=0.9, tot_iter=max(1, u_len // 4))
    amp_grad_scaler = GradScaler() if args.mixed_precision else None

    cps_w = get_current_consistency_weight(0)
    best_eval = 0.0
    best_epoch = 0

    for epoch_num in range(args.max_epoch + 1):
        loss_list, loss_cps_list, loss_sup_list = [], [], []
        model_A.train()
        model_B.train()

        for batch_l, batch_u in tqdm(
            zip(labeled_loader, unlabeled_loader),
            total=len(unlabeled_loader),
            desc=f'epoch {epoch_num}',
        ):
            optimizer_A.zero_grad()
            optimizer_B.zero_grad()

            image_l, label_l = fetch_data(batch_l)
            image_u = fetch_data(batch_u, labeled=False)
            image = torch.cat([image_l, image_u], dim=0)
            tmp_bs = image.shape[0] // 2

            with autocast(enabled=args.mixed_precision):
                output_A = model_A(image)
                output_B = model_B(image)
                del image

                output_A_l, output_A_u = output_A[:tmp_bs], output_A[tmp_bs:]
                output_B_l, output_B_u = output_B[:tmp_bs], output_B[tmp_bs:]

                loss_sup = loss_func(output_A_l, label_l) + loss_func(output_B_l, label_l)

                max_A = torch.argmax(output_A.detach(), dim=1, keepdim=True).long()
                max_B = torch.argmax(output_B.detach(), dim=1, keepdim=True).long()

                thresholds_A = adsh_A.get_thresholds(output_A_u.detach())
                thresholds_B = adsh_B.get_thresholds(output_B_u.detach())
                sample_map_A = adsh_A.cal_sampling_mask(output_A.detach(), thresholds_A)
                sample_map_B = adsh_B.cal_sampling_mask(output_B.detach(), thresholds_B)

                loss_cps = (
                    cps_loss_func(output_A, max_B.detach(), sample_map_B)
                    + cps_loss_func(output_B, max_A.detach(), sample_map_A)
                )
                loss = loss_sup + cps_w * loss_cps

            amp_grad_scaler.scale(loss).backward()
            amp_grad_scaler.step(optimizer_A)
            amp_grad_scaler.step(optimizer_B)
            amp_grad_scaler.update()

            loss_list.append(loss.item())
            loss_sup_list.append(loss_sup.item())
            loss_cps_list.append(loss_cps.item())

        writer.add_scalar('lr', get_lr(optimizer_A), epoch_num)
        writer.add_scalar('cps_w', cps_w, epoch_num)
        writer.add_scalar('loss/loss', np.mean(loss_list), epoch_num)
        writer.add_scalar('loss/sup', np.mean(loss_sup_list), epoch_num)
        writer.add_scalar('loss/cps', np.mean(loss_cps_list), epoch_num)
        writer.add_scalars(
            'thresholds/A',
            dict(zip([str(i) for i in range(config.num_cls)], print_func(thresholds_A))),
            epoch_num,
        )
        writer.add_scalars(
            'thresholds/B',
            dict(zip([str(i) for i in range(config.num_cls)], print_func(thresholds_B))),
            epoch_num,
        )
        logging.info(f'epoch {epoch_num}: loss={np.mean(loss_list):.4f}')
        logging.info(f'    thresholds A {print_func(thresholds_A)}')
        logging.info(f'    thresholds B {print_func(thresholds_B)}')

        optimizer_A.param_groups[0]['lr'] = poly_lr(
            epoch_num, args.max_epoch, args.base_lr, 0.9
        )
        optimizer_B.param_groups[0]['lr'] = poly_lr(
            epoch_num, args.max_epoch, args.base_lr, 0.9
        )
        cps_w = get_current_consistency_weight(epoch_num)

        if epoch_num % 10 == 0:
            dice_list = [[] for _ in range(config.num_cls - 1)]
            model_A.eval()
            model_B.eval()
            dice_func = SoftDiceLoss(smooth=1e-8)
            for batch in tqdm(eval_loader, desc='eval'):
                with torch.no_grad():
                    image, gt = fetch_data(batch)
                    output = (model_A(image) + model_B(image)) / 2.0
                    del image

                    shp = output.shape
                    gt = gt.long()
                    y_onehot = torch.zeros(shp).cuda()
                    y_onehot.scatter_(1, gt, 1)

                    x_onehot = torch.zeros(shp).cuda()
                    pred = torch.argmax(output, dim=1, keepdim=True).long()
                    x_onehot.scatter_(1, pred, 1)

                    dice = dice_func(x_onehot, y_onehot, is_training=False)
                    dice = dice.data.cpu().numpy()
                    for i, d in enumerate(dice):
                        dice_list[i].append(d)

            dice_mean = [np.mean(dice) for dice in dice_list]
            logging.info(
                f'evaluation epoch {epoch_num}, dice: {np.mean(dice_mean):.2f}, {dice_mean}'
            )

            if np.mean(dice_mean) > best_eval:
                best_eval = np.mean(dice_mean)
                best_epoch = epoch_num
                save_path = os.path.join(snapshot_path, 'ckpts/best_model.pth')
                torch.save(
                    {'A': model_A.state_dict(), 'B': model_B.state_dict()},
                    save_path,
                )
                logging.info(f'saving best model to {save_path}')
            logging.info(f'    best eval dice {best_eval:.2f} at epoch {best_epoch}')

            if epoch_num - best_epoch == config.early_stop_patience:
                logging.info('Early stop.')
                break

    writer.close()

# Copyright (C) 2023, Gaussian-Grouping
# Gaussian-Grouping research group, https://github.com/lkeab/gaussian-grouping
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting 
# GRAPHDECO research group, https://team.inria.fr/graphdeco

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
from scipy.spatial import cKDTree

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def masked_l1_loss(network_output, gt, mask):
    mask = mask.float()[None,:,:].repeat(gt.shape[0],1,1)
    loss = torch.abs((network_output - gt)) * mask
    loss = loss.sum() / mask.sum()
    return loss

def weighted_l1_loss(network_output, gt, weight):
    loss = torch.abs((network_output - gt)) * weight
    return loss.mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def loss_cls_3d(features, predictions, k=5, lambda_val=2.0, max_points=200000, sample_size=800):
    """
    Compute the neighborhood consistency loss for a 3D point cloud using Top-k neighbors
    and the KL divergence.
    
    :param features: Tensor of shape (N, D), where N is the number of points and D is the dimensionality of the feature.
    :param predictions: Tensor of shape (N, C), where C is the number of classes.
    :param k: Number of neighbors to consider.
    :param lambda_val: Weighting factor for the loss.
    :param max_points: Maximum number of points for downsampling. If the number of points exceeds this, they are randomly downsampled.
    :param sample_size: Number of points to randomly sample for computing the loss.
    
    :return: Computed loss value.
    """
    # Conditionally downsample if points exceed max_points
    if features.size(0) > max_points:
        indices = torch.randperm(features.size(0))[:max_points]
        features = features[indices]
        predictions = predictions[indices]


    # Randomly sample points for which we'll compute the loss
    indices = torch.randperm(features.size(0))[:sample_size]
    sample_features = features[indices]
    sample_preds = predictions[indices]

    # Compute top-k nearest neighbors directly in PyTorch
    dists = torch.cdist(sample_features, features)  # Compute pairwise distances
    _, neighbor_indices_tensor = dists.topk(k, largest=False)  # Get top-k smallest distances

    # Fetch neighbor predictions using indexing
    neighbor_preds = predictions[neighbor_indices_tensor]

    # Compute KL divergence
    kl = sample_preds.unsqueeze(1) * (torch.log(sample_preds.unsqueeze(1) + 1e-10) - torch.log(neighbor_preds + 1e-10))
    loss = kl.sum(dim=-1).mean()

    # Normalize loss into [0, 1]
    num_classes = predictions.size(1)
    normalized_loss = loss / num_classes

    return lambda_val * normalized_loss


def distance_consistency_loss(prob, xyz, labels, conf, k=8,
                              lambda_val=0.5, max_radius=0.1,
                              sample_size=4096, gated=False):
    """Local KL consistency on the 3D identity field.

    ``xyz`` and ``labels`` must be detached: the geometry and the vote
    reference do not receive gradients.  Edges are capped by ``max_radius``;
    for ``gated=True``, confident votes of different classes suppress the
    edge, protecting instance boundaries.  For ``gated=False`` the loss
    uses pure distance weights (D1/D2/D3).
    """
    from scipy.spatial import cKDTree

    n = prob.shape[0]
    if n < 2:
        return prob.sum() * 0.0
    xyz_np = xyz.detach().cpu().numpy()
    tree = cKDTree(xyz_np)
    kk = min(int(k), n)
    sample = torch.randperm(n, device=prob.device)[:min(int(sample_size), n)]
    ds, nbrs = tree.query(xyz_np, k=kk)
    ds = np.atleast_2d(ds)
    nbrs = np.atleast_2d(nbrs)
    if ds.shape[1] > 1:
        ds = ds[:, 1:]
        nbrs = nbrs[:, 1:]
    sample_np = sample.cpu().numpy()
    d = ds[sample_np]
    nbr = nbrs[sample_np]
    valid = d <= max_radius
    if not bool(valid.any()):
        return prob.sum() * 0.0

    src = prob[sample]
    i_idx = torch.as_tensor(np.broadcast_to(sample_np[:, None], nbr.shape).copy(), device=prob.device).flatten()
    j_idx = torch.as_tensor(nbr, device=prob.device).flatten()
    w = torch.as_tensor(np.where(valid, np.exp(-(d ** 2) / (2 * (max_radius / 3.0) ** 2)), 0.0),
                        dtype=torch.float32, device=prob.device).flatten()
    if gated and labels is not None:
        vl = labels.detach()
        vc = conf.detach() if conf is not None else torch.zeros_like(vl, dtype=torch.float32)
        lc = vl[i_idx]
        ln = vl[j_idx]
        both_valid = (lc >= 0) & (ln >= 0)
        conflict = both_valid & (lc != ln) & (vc[i_idx] >= 0.8) & (vc[ln] >= 0.8)
        w = torch.where(conflict, torch.zeros_like(w), w)
        one_valid = (lc >= 0) ^ (ln >= 0)
        w = torch.where(one_valid, w * 2.0, w)

    p_src = src[:, None, :].expand(-1, nbr.shape[1], -1).reshape(-1, prob.shape[1])
    p_dst = prob[j_idx]
    kl = (p_src * (torch.log(p_src + 1e-10) - torch.log(p_dst + 1e-10))).sum(dim=1)
    denom = w.sum().clamp(min=1e-6)
    loss = (w * kl).sum() / denom
    return lambda_val * loss / max(prob.shape[1], 1)

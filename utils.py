
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve
from timm.layers.helpers import make_divisible
from timm.layers.mlp import Mlp
from timm.layers.trace_utils import _assert
from timm.layers.weight_init import trunc_normal_
import torch.distributed as dist


def get_last_k_checkpoints(path, config, run_id, last_epoch, k):
    step = config["training"]["save_interval"]
    ckpts = []
    for e in range(last_epoch, last_epoch - k * step, -step):
        _path = path
        _path = os.path.join(_path, run_id, f"model_epoch_{e}.pth")
        print(_path)
        if os.path.exists(_path):
            ckpts.append(_path)
    return ckpts


def get_logger(name: str | None = None) -> logging.Logger:
    logger_name = name or __name__
    logger = logging.getLogger(logger_name)

    # Only configure if not already configured
    if not logger.hasHandlers():
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    return logger


class suppress_output:
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr

        sys.stdout = open(os.devnull, "w")
        sys.stderr = open(os.devnull, "w")

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr


def compute_eer(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    print("Unique labels:", np.unique(labels))
    if len(np.unique(labels)) < 2:
        return np.nan, np.nan
    print("Labels shape:", labels.shape)
    print("Scores shape:", scores.shape)
    print("Any NaN scores:", np.isnan(scores).any())
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr

    eer_threshold = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    return eer, eer_threshold


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



"""
Code based on timm https://github.com/huggingface/pytorch-image-models

Modifications and additions for mivolo by / Copyright 2023, Irina Tolstykh, Maxim Kuprashevich
"""
def rel_logits_1d(q, rel_k, permute_mask):
    """ Compute relative logits along one dimension

    As per: https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2
    Originally from: `Attention Augmented Convolutional Networks` - https://arxiv.org/abs/1904.09925

    Args:
        q: (batch, width, dim)
        rel_k: (2 * width - 1, dim)
        permute_mask: permute output dim according to this
    """
    B, W, dim = q.shape
    x = (q @ rel_k.transpose(-1, -2))
    # x = x.reshape(-1, W, 2 * W -1)
    x = x.reshape(B, W, 2 * W - 1)

    # pad to shift from relative to absolute indexing
    x_pad = F.pad(x, [0, 1]).flatten(1)
    x_pad = F.pad(x_pad, [0, W - 1])

    # reshape and slice out the padded elements
    # x_pad = x_pad.reshape(-1, W + 1, 2 * W - 1)
    x_pad = x_pad.reshape(B, W + 1, 2 * W - 1)
    x = x_pad[:, :W, W - 1:]
    x = x.permute(permute_mask)
    # reshape and tile
    # x = x.reshape(B, H, 1, W, W).expand(-1, -1, H, -1, -1)
    return x



class PosEmbedRel1D(nn.Module):
    """ Relative Position Embedding
    As per: https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2
    Originally from: `Attention Augmented Convolutional Networks` - https://arxiv.org/abs/1904.09925
    """
    def __init__(self, feat_size, dim_head, scale):
        super().__init__()
        # self.height, self.width = to_2tuple(feat_size)
        self.width = feat_size
        self.dim_head = dim_head
        # self.height_rel = nn.Parameter(torch.randn(self.height * 2 - 1, dim_head) * scale)
        self.width_rel = nn.Parameter(torch.randn(self.width * 2 - 1, dim_head) * scale)

    def forward(self, q):
        B, W, _ = q.shape # B, width, dim

        # relative logits in width dimension.
        q = q.reshape(B, self.width, -1)
        rel_logits_w = rel_logits_1d(q, self.width_rel, permute_mask=(0, 1, 2))

        rel_logits =  rel_logits_w
        rel_logits = rel_logits.reshape(B, W, W)
        return rel_logits



class CrossBottleneckAttn1D(nn.Module):
    def __init__(
        self,
        dim,
        dim_out=None,
        feat_size=None,
        stride=1,
        num_heads=4,
        dim_head=None,
        qk_ratio=1.0,
        qkv_bias=False,
        scale_pos_embed=False,
    ):
        super().__init__()
        assert feat_size is not None, "A concrete feature size matching expected input (H, W) is required"
        dim_out = dim_out or dim
        # assert dim_out % num_heads == 0

        self.num_heads = num_heads
        self.dim_head_qk = dim_head or make_divisible(dim_out * qk_ratio, divisor=8) // num_heads
        self.dim_head_v = dim_out // self.num_heads
        self.dim_out_qk = num_heads * self.dim_head_qk
        self.dim_out_v = num_heads * self.dim_head_v
        self.scale = self.dim_head_qk**-0.5
        self.scale_pos_embed = scale_pos_embed


        self.qkv_f = nn.Conv1d(dim, self.dim_out_qk * 2 + self.dim_out_v, 1, bias=qkv_bias)
        self.qkv_p = nn.Conv1d(dim, self.dim_out_qk * 2 + self.dim_out_v, 1, bias=qkv_bias)

        # NOTE I'm only supporting relative pos embedding for now
        self.pos_embed = PosEmbedRel1D(feat_size, dim_head=self.dim_head_qk, scale=self.scale)

        self.norm = nn.LayerNorm([self.dim_out_v * 2, feat_size])
        mlp_ratio = 4
        self.mlp = Mlp(
            in_features=self.dim_out_v * 2,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            out_features=dim_out,
            drop=0,
            use_conv=True,
        )

        self.pool = nn.AvgPool1d(2,1) if stride == 2 else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        trunc_normal_(self.qkv_f.weight, std=self.qkv_f.weight.shape[1] ** -0.5)  # fan-in
        trunc_normal_(self.qkv_p.weight, std=self.qkv_p.weight.shape[1] ** -0.5)  # fan-in
        trunc_normal_(self.pos_embed.width_rel, std=self.scale)

    def get_qkv(self, x, qvk_conv):
        B, C, W = x.shape
        x = qvk_conv(x)  # B, (2 * dim_head_qk + dim_head_v) * num_heads, W
        q, k, v = torch.split(x, [self.dim_out_qk, self.dim_out_qk, self.dim_out_v], dim=1)
        q = q.reshape(B * self.num_heads, self.dim_head_qk, W).transpose(-1, -2)
        k = k.reshape(B * self.num_heads, self.dim_head_qk, W)  # no transpose, for q @ k
        v = v.reshape(B * self.num_heads, self.dim_head_v, W).transpose(-1, -2)

        return q, k, v


    def apply_attn(self, q, k, v, B, W, dropout=None):
        if self.scale_pos_embed:
            attn = (q @ k + self.pos_embed(q)) * self.scale  # B * num_heads, H * W, H * W
        else:
            attn = (q @ k) * self.scale + self.pos_embed(q)
        attn = attn.softmax(dim=-1)
        if dropout:
            attn = dropout(attn)

        out = (attn @ v).transpose(-1, -2).reshape(B, self.dim_out_v, W)  # B, dim_out, H, W
        return out


    def forward(self, x):
        B, C, W = x.shape
        dim = int(C / 2)
        x1 = x[:, :dim, :]
        x2 = x[:, dim:, :]
        # _assert(H == self.pos_embed.height, "")
        _assert(W == self.pos_embed.width, "")

        q_f, k_f, v_f = self.get_qkv(x1, self.qkv_f)
        q_p, k_p, v_p = self.get_qkv(x2, self.qkv_p)

        # person to face
        out_f = self.apply_attn(q_f, k_p, v_p, B, W)
        # face to person
        out_p = self.apply_attn(q_p, k_f, v_f, B, W)

        x_pf = torch.cat((out_f, out_p), dim=1)  # B, dim_out * 2, W
        x_pf = self.norm(x_pf)
        x_pf = self.mlp(x_pf.unsqueeze(2)) # B, dim_out * 2, 1, W -> B, dim_out, H-fake, W

        out = self.pool(x_pf)
        return out.squeeze(2)



def gather_predictions(preds, labels, scores, device):
    """
    Gather predictions/labels/scores from all GPUs.
    """
    preds = torch.tensor(preds, device=device, dtype=torch.long)
    labels = torch.tensor(labels, device=device, dtype=torch.long)
    scores = torch.tensor(scores, device=device, dtype=torch.float32)

    # Each rank can have a different number of samples.
    local_size = torch.tensor(
        [len(preds)],
        device=device,
        dtype=torch.long
    )

    sizes = [
        torch.zeros_like(local_size)
        for _ in range(dist.get_world_size())
    ]

    dist.all_gather(sizes, local_size)

    sizes = [int(x.item()) for x in sizes]
    max_size = max(sizes)

    def pad_tensor(x, max_size):
        if len(x) == max_size:
            return x

        padding = torch.zeros(
            max_size - len(x),
            device=device,
            dtype=x.dtype
        )

        return torch.cat([x, padding])

    preds = pad_tensor(preds, max_size)
    labels = pad_tensor(labels, max_size)
    scores = pad_tensor(scores, max_size)

    gathered_preds = [
        torch.zeros_like(preds)
        for _ in range(dist.get_world_size())
    ]

    gathered_labels = [
        torch.zeros_like(labels)
        for _ in range(dist.get_world_size())
    ]

    gathered_scores = [
        torch.zeros_like(scores)
        for _ in range(dist.get_world_size())
    ]

    dist.all_gather(gathered_preds, preds)
    dist.all_gather(gathered_labels, labels)
    dist.all_gather(gathered_scores, scores)

    all_preds = []
    all_labels = []
    all_scores = []

    for i, size in enumerate(sizes):
        all_preds.extend(gathered_preds[i][:size].cpu().numpy())
        all_labels.extend(gathered_labels[i][:size].cpu().numpy())
        all_scores.extend(gathered_scores[i][:size].cpu().numpy())

    return all_preds, all_labels, all_scores


def reduce_sum(value, device):
    """
    Sum a scalar across all GPUs.
    """
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item()
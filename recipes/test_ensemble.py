from sklearn.metrics import f1_score
import torch
import numpy as np
from utils import compute_eer
import os

@torch.no_grad()
def test_ensemble(model, checkpoints, test_loader, criterion, device):
    all_labels = []
    all_probs = []

    for item in test_loader:
        all_labels.extend(item["label"].detach().cpu().numpy())

    for ckpt_path in checkpoints:
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        probs_per_ckpt = []

        for item in test_loader:
            waveforms = item["waveform"].to(device)
            labels = item["label"].to(device)

            outputs = model(waveforms).squeeze(dim=1)
            probs = torch.sigmoid(outputs)

            probs_per_ckpt.append(probs.cpu())

        probs_per_ckpt = torch.cat(probs_per_ckpt, dim=0)
        all_probs.append(probs_per_ckpt)

    # Average probabilities across checkpoints
    mean_probs = torch.stack(all_probs, dim=0).mean(dim=0)

    preds = (mean_probs + 0.5).int().numpy()
    labels = np.array(all_labels)

    acc = (preds == labels).mean()
    f1 = f1_score(labels, preds)
    eer = compute_eer(labels, mean_probs.numpy())

    return {
        "acc": acc,
        "f1": f1,
        "eer": eer,
    }


@torch.no_grad()
def test_ensemble_ema(model, checkpoints, test_loader, device, alpha=0.95):
    """
    checkpoints: list ordered from oldest -> newest
    """
    print(checkpoints)
    checkpoints = checkpoints[::-1]
    print(checkpoints)
    all_labels = []
    for item in test_loader:
        all_labels.extend(item["label"].numpy())
    labels = np.array(all_labels)

    n = len(checkpoints)
    weights = torch.tensor([alpha ** (n - 1 - i) for i in range(n)])
    weights = weights / weights.sum()  # normalize

    weighted_probs = None

    for w, ckpt_path in zip(weights, checkpoints):
        raw_path = ckpt_path
        ckpt_path = os.path.expandvars(raw_path)
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        probs = []
        for item in test_loader:
            waveforms = item["waveform"].to(device)
            outputs = model(waveforms).squeeze(1)
            probs.append(torch.sigmoid(outputs).cpu())

        probs = torch.cat(probs)

        if weighted_probs is None:
            weighted_probs = w * probs
        else:
            weighted_probs += w * probs

    preds = (weighted_probs + 0.5).int().numpy()

    return {
        "acc": (preds == labels).mean(),
        "f1": f1_score(labels, preds),
        "eer": compute_eer(labels, weighted_probs.numpy()),
    }


def test_ensemble_ema_emofake(model, checkpoints, test_loader, test_loader_eng, test_loader_chin, device, alpha=0.95):
    both = test_ensemble_ema(model, checkpoints, test_loader, device, alpha)
    eng =  test_ensemble_ema(model, checkpoints, test_loader_eng, device, alpha)
    chin = test_ensemble_ema(model, checkpoints, test_loader_chin, device, alpha)

    return {"both": {
                "acc": both["acc"],
                "f1":  both["f1"],
                "eer":  both["eer"]
            },
            "eng": {
                "acc": eng["acc"],
                "f1":  eng["f1"],
                "eer":  eng["eer"]
            },
            "chin": {
                "acc": chin["acc"],
                "f1":  chin["f1"],
                "eer":  chin["eer"]
            }
                }

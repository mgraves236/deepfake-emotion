from config import target_sr, target_len_s
import torch
from torch.utils.data import DataLoader
import torchaudio
from utils import compute_eer
from sklearn.metrics import f1_score

def validte_one_epoch(model, val_loader, criterion, device):
    all_preds, all_labels, all_scores = [], [], []
    running_loss, correct, total = 0.0, 0, 0
    for item in val_loader:
        waveforms, labels = item["waveform"].to(device), item["label"].to(device)

        outputs = model(waveforms)

        loss = criterion(outputs.squeeze(dim=1), labels.float())
        running_loss += loss.item()
        preds = (outputs > 0.5).int()
        correct += (preds == labels.int()).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(outputs.cpu().detach().numpy())

    epoch_acc = 100. * correct / total
    epoch_f1 = f1_score(all_labels, all_preds)
    epoch_eer = compute_eer(all_labels, all_scores)

    return {"acc": epoch_acc, "f1": epoch_f1, "eer": epoch_eer, "loss": running_loss / len(val_loader)}



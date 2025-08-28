from config import target_sr, target_len_s
import torch
from torch.utils.data import DataLoader
import torchaudio
from utils import compute_eer
from sklearn.metrics import f1_score

def test(model, test_loader, criterion, device):
    all_preds, all_labels, all_scores = [], [], []
    running_loss, correct, total = 0.0, 0, 0
    for item in test_loader:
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

    acc = 100. * correct / total
    f1 = f1_score(all_labels, all_preds)
    eer = compute_eer(all_labels, all_scores)

    return {"acc": acc, "f1": f1, "eer": eer, "loss": running_loss/len(test_loader)}

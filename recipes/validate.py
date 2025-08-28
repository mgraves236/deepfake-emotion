from config import target_sr, target_len_s
import torch
from torch.utils.data import DataLoader
import torchaudio
from utils import compute_eer
rom sklearn.metrics import f1_score

def validte_one_epoch(model, val_loader, criterion, device):
    all_preds, all_labels, all_scores = [], [], []
    running_loss, correct, total = 0.0, 0, 0
    for item in val_loader:
        paths, labels = item["path"], item["label"].to(device)
        waveforms = []
        for file_path in paths:
            waveform, sr = torchaudio.load(file_path)
            if sr != target_sr:
                waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(waveform)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0)
            target_len = target_len_s * target_sr
            if waveform.size(1) < target_len:
                waveform = torch.nn.functional.pad(waveform, (0, target_len - waveform.size(1)))
            else:
                waveform = waveform[:, :target_len]

            waveforms.append(waveform.squeeze(0))
        waveforms = torch.stack(waveforms).to(device)

        outputs = model(waveforms)

        loss = criterion(outputs, labels)
        running_loss += loss.item()
        preds = (outputs > 0.5).int()
        correct += (preds == labels.int()).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(outputs.cpu().numpy())

    epoch_acc = 100. * correct / total
    epoch_f1 = f1_score(all_labels, all_preds)
    epoch_eer = compute_eer(all_labels, all_scores)

    return {"acc": epoch_acc, "f1": epoch_f1, "eer": epoch_eer, "loss": running_loss/len(val_loader)}


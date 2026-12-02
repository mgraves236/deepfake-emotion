from sklearn.metrics import f1_score
import torch
import torch.distributed as dist
from utils import compute_eer, gather_predictions


def validate_one_epoch(model, val_loader, criterion, device):
    model.eval()
    all_preds, all_labels, all_scores = [], [], []
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for item in val_loader:
            waveforms = item["waveform"].to(
                device,
                non_blocking=True,
            )

            labels = item["label"].to(
                device,
                non_blocking=True,
            )

            outputs, emb = model(waveforms)

            loss = criterion(outputs.squeeze(dim=1), labels.float())
            running_loss += loss.item()
            preds = (torch.sigmoid(outputs.squeeze(dim=1)) + 0.5).int()
            correct += (preds == labels).sum()
            total += labels.numel()

            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())
            all_scores.extend(outputs.detach().cpu().detach().numpy())

        epoch_acc = correct / total
        epoch_f1 = f1_score(all_labels, all_preds)
        epoch_eer = compute_eer(all_labels, all_scores)


    return {"acc": epoch_acc, "f1": epoch_f1, "eer": epoch_eer, "loss": running_loss / len(val_loader)}

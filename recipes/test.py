from sklearn.metrics import f1_score
import torch
from collections import defaultdict
import numpy as np

from utils import compute_eer, get_logger

logger = get_logger()


def test(model, test_loader, criterion, device):
    model.eval()
    all_preds, all_labels, all_scores, all_emb = [], [], [], []
    running_loss, correct, total = 0.0, 0, 0

    # Per-emotion containers
    emotion_data = defaultdict(lambda: {
        "preds": [],
        "labels": [],
        "scores": [],
        "emb": [],
        "correct": 0,
        "total": 0
    })

    with torch.no_grad():

        for item in test_loader:
            waveforms, labels = item["waveform"].to(device), item["label"].to(device)
            emotion_labels = item["target_emotion"]

            outputs = model(waveforms)
            outputs = outputs.to(device)
            logits = outputs.mean(dim=1)

            loss = criterion(logits, labels.float())
            running_loss += loss.item()
            preds = (torch.sigmoid(logits) + 0.5).int()
            correct += (preds == labels).sum()
            total += labels.numel()

            # Global metrcis
            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())
            all_scores.extend(logits.detach().cpu().numpy())

            # Per-emotion metrics
            for i in range(len(emotion_labels)):
                emotion = emotion_labels[i]

                emotion_data[emotion]["preds"].append(preds[i].detach().cpu().numpy())
                emotion_data[emotion]["labels"].append(labels[i].detach().cpu().numpy())

                emotion_data[emotion]["scores"].append(logits[i].detach().cpu().numpy())

                emotion_data[emotion]["correct"] += (preds[i] == labels[i]).detach().cpu().numpy()
                emotion_data[emotion]["total"] += 1

    acc = correct / total
    f1 = f1_score(all_labels, all_preds)
    eer = compute_eer(all_labels, all_scores)
    results = {}
    results["global"] = {"acc": acc, "f1": f1, "eer": eer[0], "loss": running_loss / len(test_loader)}

    # Per-emotion metrics
    results["per_emotion"] = {}
    for emotion, data in emotion_data.items():
        if data["total"] == 0:
            continue
        acc =  data["correct"] / data["total"]
        # print(emotion)
        emotion_eer, _ = compute_eer(data["labels"], data["scores"])
        results["per_emotion"][emotion] = {
                "acc":acc,
                "f1": f1_score(data["labels"], data["preds"]),
                "eer": emotion_eer,
            }

    return results


def test_emofake(model, test_loader,  test_loader_eng, test_loader_chin, criterion, device):
    test_res_last_eng = test(model=model, test_loader=test_loader_eng, criterion=criterion, device=device)

    test_res_last_chin = test(model=model, test_loader=test_loader_chin, criterion=criterion, device=device)

    test_res_last = test(model=model, test_loader=test_loader, criterion=criterion, device=device)

    return {"both": test_res_last,
            "eng": test_res_last_eng,
            "chin": test_res_last_chin}

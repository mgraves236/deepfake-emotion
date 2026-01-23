from sklearn.metrics import f1_score
import torch

from utils import compute_eer


def test(model, test_loader, criterion, device):
    model.eval()
    all_preds, all_labels, all_scores = [], [], []
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():

        for item in test_loader:
            waveforms, labels = item["waveform"].to(device), item["label"].to(device)

            outputs = model(waveforms)
            # print(outputs.shape)
            outputs = outputs.to(device)
            #outputs = outputs.mean(dim=2).mean(dim=1) #wav2vec
            #outputs = outputs.mean(dim=2).mean(dim=1).mean(dim=1).mean(dim=1)   # lfcc
            # outputs = outputs.mean(dim=1) #e2v
            #outputs = outputs.mean(dim=1).mean(dim=1) # uni-speech-sat
            # outputs = outputs.unsqueeze(dim=1)

            loss = criterion(outputs.squeeze(dim=1), labels.float())
            running_loss += loss.item()
            preds = (torch.sigmoid(outputs.squeeze(dim=1)) + 0.5).int()
            correct += (preds == labels).sum()
            total += labels.numel()

            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())
            all_scores.extend(outputs.detach().cpu().numpy())

    acc = correct / total
    f1 = f1_score(all_labels, all_preds)
    eer = compute_eer(all_labels, all_scores)

    return {"acc": acc, "f1": f1, "eer": eer, "loss": running_loss / len(test_loader)}


def test_emofake(model, test_loader,  test_loader_eng, test_loader_chin, criterion, device):
    test_res_last_eng = test(model=model, test_loader=test_loader_eng, criterion=criterion, device=device)
    test_last_acc_eng = test_res_last_eng["acc"]
    test_last_f1_eng = test_res_last_eng["f1"]
    test_last_eer_eng = test_res_last_eng["eer"]

    test_res_last_chin = test(model=model, test_loader=test_loader_chin, criterion=criterion, device=device)
    test_last_acc_chin = test_res_last_chin["acc"]
    test_last_f1_chin = test_res_last_chin["f1"]
    test_last_eer_chin = test_res_last_chin["eer"]


    test_res_last = test(model=model, test_loader=test_loader, criterion=criterion, device=device)
    test_last_acc = test_res_last["acc"]
    test_last_f1 = test_res_last["f1"]
    test_last_eer = test_res_last["eer"]
    return {"both": {
                "acc": test_last_acc,
                "f1": test_last_f1,
                "eer": test_last_eer
            },
            "eng": {
                "acc": test_last_acc_eng,
                "f1": test_last_f1_eng,
                "eer": test_last_eer_eng
            },
            "chin": {
                "acc": test_last_acc_chin,
                "f1": test_last_f1_chin,
                "eer": test_last_eer_chin
            }
                }

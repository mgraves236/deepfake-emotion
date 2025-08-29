from dataloaders.emofake_loader import EmoFakeDataset
from dataloaders.emospooftts_loader import EmoSpoofTTSDataset
from config import emofake_dir, esd_dir, esd_gendermap, emofake_sources, batch_size, learning_rate, dataset_name, emospooftts_dir, emospooftts_split, target_sr, target_len_s, num_epochs, save_interval, checkpoint_path, aug_prob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchaudio
from utils import compute_eer
from sklearn.metrics import f1_score
from recipes.validate import validte_one_epoch
import os
from recipes.test import test

def train_model(model, device, run):
    if dataset_name == "emofake":
        train_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources,
                                       subset='train', aug=True)
        dev_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources,
                                     subset='dev', aug=False)
        test_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources,
                                      subset='test', aug=False)

    if dataset_name == "emospooftts":
        train_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split,
                                           speaker_gender_map=esd_gendermap, subset='train', aug=True)
        dev_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split,
                                         speaker_gender_map=esd_gendermap, subset='dev', aug=False)
        test_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split,
                                          speaker_gender_map=esd_gendermap, subset='test', aug=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training Loop
    for epoch in range(num_epochs):
        all_preds, all_labels, all_scores = [], [], []
        running_loss, correct, total = 0.0, 0, 0
        best_f1 = 0.0
        for index, item in enumerate(train_loader):
            waveforms, labels = item["waveform"].to(device), item["label"].to(device)
            print(index)
            outputs = model(waveforms)

            optimizer.zero_grad()
            # print(outputs)
            loss = criterion(outputs.squeeze(dim=1), labels.float())
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = (outputs > 0.5).int()
            correct += (preds == labels.int()).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(outputs.cpu().detach().numpy())

        epoch_acc = correct / total
        epoch_f1 = f1_score(all_labels, all_preds)
        epoch_eer = compute_eer(all_labels, all_scores)
        loss = running_loss / len(train_loader)

        run["train/acc"].log(epoch_acc)
        run["train/f1"].log(epoch_f1)
        run["train/eer"].log(epoch_eer[0])
        run["train/loss"].log(loss)

        print(f"TRAINING\t EPOCH {epoch} \t ACC {epoch_acc} \t F1-SCORE {epoch_f1} \t EER {epoch_eer[0]} \t LOSS {loss}")

        # Validate model
        val_res = validte_one_epoch(model=model, val_loader=dev_loader, criterion=criterion, device=device)
        val_acc = val_res["acc"]
        val_f1 = val_res["f1"]
        val_eer = val_res["eer"]
        val_loss = val_res["loss"]

        run["val/acc"].log(val_acc)
        run["val/f1"].log(val_f1)
        run["val/eer"].log(val_eer[0])
        run["val/loss"].log(val_loss)

        print(f"VALIDATION\t EPOCH {epoch} \t ACC {val_acc} \t F1-SCORE {val_f1} \t EER {val_eer[0]} \t LOSS {val_loss}")

        run_id = run["sys/id"].fetch()
        exists = os.path.exists(os.path.join(checkpoint_path, run_id))
        if not exists:
            os.makedirs(os.path.join(checkpoint_path, run_id))

        if val_f1 > best_f1:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(checkpoint_path, run_id, "model_best.pth"))
            print(f"Best model saved at epoch {epoch}.")

        if epoch % save_interval == 0 or epoch == num_epochs - 1:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(checkpoint_path, run_id, f"model_epoch_{epoch}.pth"))
            print(f"Model saved at epoch {epoch}.")


    checkpoint = torch.load(os.path.join(checkpoint_path, run_id, f"model_epoch_{num_epochs - 1}.pth"))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    test_res_last = test(model, test_loader, device)
    test_last_acc = test_res_last["acc"]
    test_last_f1 = test_res_last["f1"]
    test_last_eer = test_res_last["eer"]
    print(
        f"TEST LAST MODEL \t ACC {test_last_acc} \t F1-SCORE {test_last_f1} \t EER {test_last_eer[0]}")

    checkpoint = torch.load(os.path.join(checkpoint_path, run_id, f"model_best.pth"))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    test_res_best = test(model, test_loader, device)
    test_best_acc = test_res_best["acc"]
    test_best_f1 = test_res_best["f1"]
    test_best_eer = test_res_best["eer"]
    print(
        f"TEST BEST MODEL \t ACC {test_best_acc} \t F1-SCORE {test_best_f1} \t EER {test_best_eer[0]}")

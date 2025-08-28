from dataloaders.emofake_loader import EmoFakeDataset
from dataloaders.emospooftts_loader import EmoSpoofTTSDataset
from config import emofake_dir, esd_dir, esd_gendermap, emofake_sources, batch_size, learning_rate, dataset_name, emospooftts_dir, emospooftts_split, target_sr, target_len_s, num_epochs, save_interval, checkpoint_path, aug_prob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchaudio
from utils import compute_eer
rom sklearn.metrics import f1_score
from validate import validte_one_epoch
import os

def train_model(model, device):
    if dataset_name == "emofake":
        train_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='train', aug=True)
        dev_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='dev', aug=False)
        test_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='test', aug=False)

    if dataset_name == "emospooftts":
        train_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='train', aug=True)
        dev_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='dev', aug=False)
        test_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='test', aug=False)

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
        for item in train_loader:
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

            optimizer.zero_grad()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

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
        loss = running_loss/len(train_loader)

        print(f"TRAINING\t EPOCH {epoch} \t ACC {epoch_acc} \t F1-SCORE {epoch_f1} \t EER {epoch_eer} \t LOSS {loss}")


        # Validate model
        val_res = validte_one_epoch(model=model, val_loader=dev_loader, criterion=criterion, device=device)
        val_acc = val_res["acc"]
        val_f1 = val_res["f1"]
        val_eer = val_res["eer"]
        val_loss = val_res["loss"]

        print(f"VALIDATION\t EPOCH {epoch} \t ACC {val_acc} \t F1-SCORE {val_f1} \t EER {val_eer} \t LOSS {val_loss}")

        if val_f1 > best_f1:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }, os.path.join(checkpoint_path, "model_best.pth"))
            print(f"Best model saved at epoch {epoch}.")

        if epoch % save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }, os.path.join(checkpoint_path, f"model_epoch_{epoch}.pth"))
            print(f"Model saved at epoch {epoch}.")



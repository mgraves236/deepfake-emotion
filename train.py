from emofake_loader import EmoFakeDataset
from emospooftts_loader import EmoSpoofTTSDataset
from config import emofake_dir, esd_dir, esd_gendermap, emofake_sources, batch_size, learning_rate, dataset_name, emospooftts_dir, emospooftts_split, target_sr, target_len_s, num_epochs
import torch
from model import EmoDeepfakeDetector
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchaudio


def train_model(model, device):
    if dataset_name == "emofake":
        train_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='train')
        dev_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='dev')
        test_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='test')

    if dataset_name == "emospooftts":
        train_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='train')
        dev_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='dev')
        test_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='test')

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    print(len(train_loader))

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training Loop
    for epoch in range(num_epochs):
        running_loss, correct, total = 0.0, 0, 0
        for item in train_loader:
            paths, labels = item["path"], item["label"]
            print(paths)


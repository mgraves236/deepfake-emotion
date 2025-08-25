from emofake_loader import EmoFakeDataset
from emospooftts_loader import EmoSpoofTTSDataset
from config import emofake_dir, esd_dir, esd_gendermap, emofake_sources, batch_size, learning_rate, dataset_name, emospooftts_dir, emospooftts_split, target_sr, target_len_s, num_epochs
import torch
from model import EmoDeepfakeDetector
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchaudio
from utils import suppress_output

def train_model(model, device, emo_model_name, df_model_name, emo_model, df_model, emo_processor=None):
    if dataset_name == "emofake":
        train_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='train')
        dev_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='dev')
        # test_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='test')

    if dataset_name == "emospooftts":
        train_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='train')
        dev_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='dev')
        # test_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='test')

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False)
    # test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training Loop
    for epoch in range(num_epochs):
        running_loss, correct, total = 0.0, 0, 0
        for item in train_loader:
            paths, labels = item["path"], item["label"].to(device)
            print(paths)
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

            # Extract emotional embedding
            if emo_model_name == "wav2vec":
                inputs_processed_emo = emo_processor(waveforms, sampling_rate=16000, return_tensors="pt", padding=True)
                inputs_processed_emo.input_values = inputs_processed_emo.input_values.squeeze(0).to(device)
                emb = emo_model(inputs_processed_emo.input_values)  # T x 1024
                emb = emb.last_hidden_state
                emo_emb = emb.mean(dim=1).squeeze(0) # bs x 1024

            if emo_model_name == "emotion2vec":
                with suppress_output():
                    inputs_processed = torch.clone(waveforms)
                    inputs_processed = list(inputs_processed)
                    outputs = emo_model(input=inputs_processed, granularity="utterance", extract_embedding=True)
                emb = []
                for output in outputs:
                    emb.append(torch.tensor(output['feats']))
                emo_emb = torch.stack(emb) # bs x 768
                print(emo_emb.shape)



            # outputs = model(emo_emb, df_emb)
            #
            #
            # optimizer.zero_grad()
            # outputs = model(mel_specs)
            # loss = criterion(outputs, labels)
            # loss.backward()
            # optimizer.step()
            #
            # running_loss += loss.item()
            # preds = (outputs > 0.5).int()
            # correct += (preds == labels.int()).sum().item()
            # total += labels.size(0)

        #print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}, Acc: {correct/total:.2f}")

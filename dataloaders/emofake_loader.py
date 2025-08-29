import os
from torch.utils.data import Dataset
from config import label_mapping
from config import rd_seed, label_mapping, target_sr, target_len_s, aug_prob, rawboost_algo
import torchaudio
import torch
from dataloaders.data_augmentation import apply_augmentation
import random

class EmoFakeDataset(Dataset):
    def __init__(self, root, speaker_gender_map=None, source_map = None, subset=None, aug=False):

        self.root = root
        self.speaker_gender_map = speaker_gender_map or {}
        self.source_map = source_map or {}
        self.entries = []
        self.aug = aug

        for language in ["English", "Chinese"]:
            lang_dir = os.path.join(root, language)

            for split in ["train", "dev", "test"]:
                if subset and split != subset:
                    continue

                split_dir = os.path.join(lang_dir, split)
                list_path = os.path.join(split_dir, "label.txt")
                wav_dir = os.path.join(split_dir, "wav")

                if not os.path.exists(list_path):
                    continue

                with open(list_path, "r") as f:
                    for line in f:
                        filename, label = line.strip().split()
                        self.entries.append({
                            "filename": filename,
                            "label": label,
                            "wav_dir": wav_dir,
                            "language": language,
                            "subset": split,
                        })

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        filename = entry["filename"]
        label = entry["label"]
        audio_path = os.path.join(entry["wav_dir"], filename)

        # Parse filename
        name = os.path.splitext(filename)[0]
        parts = name.split("_")
        speaker_id = "-"
        source = "-"
        utterance_id = "-"
        source_emotion = "-"
        target_emotion = "-"
        if label == "bonafide":
            source_emotion = parts[1]
            target_emotion = "-"
            speaker_id = parts[0]
            source = "-"
            utterance_id = parts[2]
        elif label == "spoof":
            source = self.source_map[parts[0]].lower()
            emotions = parts[1].split("2")
            source_emotion = emotions[0]
            target_emotion = emotions[1].lower()
            speaker_id = parts[2]
            utterance_id = parts[3]
        gender = self.speaker_gender_map.get(speaker_id, "-")

        waveform, sr = torchaudio.load(audio_path)
        # Sample to desired target rate
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(waveform)
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0)
        # Cut/pad to desired length
        target_len = target_len_s * target_sr
        if waveform.size(1) < target_len:
            waveform = torch.nn.functional.pad(waveform, (0, target_len - waveform.size(1)))
        else:
            waveform = waveform[:, :target_len]

        if self.aug and random.random() < aug_prob:
            apply_augmentation(waveform=waveform, sr=target_sr, algorithm=rawboost_algo)

        sample = {
            "path": audio_path,
            "waveform": waveform,
            "speaker_id": speaker_id,
            "gender": gender,
            "source_emotion": source_emotion.lower(),
            "target_emotion": target_emotion,
            "utterance_id": utterance_id,
            "label": label_mapping[label],
            "source": source,
            "language": entry["language"].lower(),
            "subset": entry["subset"].lower()
        }

        return sample

import os
import random
import torch
import torchaudio
import pandas as pd

from torch.utils.data import Dataset
from dataloaders.data_augmentation import apply_augmentation

# Loading the whole dataset as evaluation data
class ASV5Dataset(Dataset):
    def __init__(
        self,
        root: str,
        config: dict,
        aug: bool = False,
    ):
        raw_path = root
        root_path = os.path.expandvars(raw_path)
        self.root = root_path
        print(root_path)
        self.entries = []
        self.aug = aug
        self.config = config

        self.target_sr = config["audio"]["target_sr"]
        self.target_len_s = config["audio"]["target_len_s"]
        self.aug_prob = config["training"]["aug_prob"]
        self.rawboost_algo = config["training"]["rawboost_algo"]
        self.label_mapping = config["dataset_mapping"]["label_mapping"]

        metadata = pd.read_csv(os.path.join(root, "ASVspoof5.eval.track_1.tsv"), sep=' ', header=None, names=["SPEAKER_ID",
                                                                                                  "FLAC_FILE_NAME", "SPEAKER_GENDER",
                                                                                                  "CODEC", "CODEC_Q", "CODEC_SEED",
                                                                                                  "ATTACK_TAG", "ATTACK_LABEL",
                                                                                                  "KEY", "TMP"])
        wav_dir = os.path.join(root, "flac_E_eval")
        # print(metadata.head())
        for _, row in metadata.iterrows():
            file_path = os.path.join(wav_dir, str(row["FLAC_FILE_NAME"]) +  ".flac")

            if os.path.exists(file_path):

                self.entries.append({
                    "filename": str(row["FLAC_FILE_NAME"]),
                    "path": file_path,
                    "speaker_id": row["SPEAKER_ID"],
                    "language": "english",
                    "label": row["KEY"],
                })

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        filename = entry["filename"]
        label = entry["label"]
        audio_path = entry["path"]

        waveform, sr = torchaudio.load(audio_path)
        # Sample to desired target rate
        if sr != self.target_sr:
            waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.target_sr)(waveform)
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        elif waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        # Cut/pad to desired length
        target_len = self.target_len_s * self.target_sr
        if waveform.size(1) < target_len:
            waveform = torch.nn.functional.pad(waveform, (0, target_len - waveform.size(1)))
        else:
            waveform = waveform[:, :target_len]

        if self.aug and random.random() < self.aug_prob:
            waveform = apply_augmentation(waveform=waveform, sr=self.target_sr, algorithm=self.rawboost_algo)

        if not isinstance(waveform, torch.Tensor):
            waveform = torch.from_numpy(waveform).float()

        if not isinstance(waveform, torch.Tensor):
            raise TypeError(f"Got {type(waveform)} from {audio_path}")

        sample = {
            "path": audio_path,
            "waveform": waveform,
            "label": self.label_mapping[label],
        }

        return sample

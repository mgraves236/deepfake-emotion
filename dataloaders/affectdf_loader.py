import os
import random

import torch
import torchaudio
from torch.utils.data import Dataset

from dataloaders.data_augmentation import apply_augmentation


class AffectDFDataset(Dataset):
    def __init__(
        self,
        root: str,
        config: dict,
        subset: str | None = None,
        aug: bool = False,
        test: str = ""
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
        self.protocols_dir = os.path.join(self.root, "protocols")

        self.resamplers = {}

        # Training
        for split in ["train", "test", "dev"]:
            if subset and split != subset:
                continue
            split_dir = os.path.join(self.root, split)
            match split:
                case "train":
                    list_path = os.path.join(self.protocols_dir, "train_protocol.txt")
                case "dev":
                    list_path = os.path.join(self.protocols_dir, "dev_protocol.txt")
                case "test":
                    list_path = os.path.join(self.protocols_dir, "test_protocol.txt")
                case _:
                    list_path = os.path.join(self.protocols_dir, "test_protocol.txt")
            if not os.path.exists(list_path):
                continue

            with open(list_path, "r") as f:
                for line in f:
                    speaker_id, audio_id, attack_id, emotion, generation_type, generation_model, label = line.strip().split()
                    filename = audio_id + ".wav"
                    self.entries.append(
                        {
                            "filename": audio_id + ".wav",
                            "path": os.path.join(split_dir, filename),
                            "speaker_id": speaker_id,
                            "audio_id": audio_id,
                            "attack_id": attack_id,
                            "target_emotion": emotion.lower(),
                            "generation_type": generation_type,
                            "generation_model": generation_model,
                            "label": label,
                            "subset": split.lower(),
                        }
                    )


    def __len__(self):
        return len(self.entries)

    def _resample(self, waveform, sr):

        if sr == self.target_sr:
            return waveform

        if sr not in self.resamplers:
            self.resamplers[sr] = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=self.target_sr,
            )

        return self.resamplers[sr](waveform)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        filename = entry["filename"]
        label = entry["label"]
        audio_path = entry["path"]

        waveform, sr = torchaudio.load(audio_path)
        # # Sample to desired target rate
        # if sr != self.target_sr:
        #     waveform = self._resample(waveform, sr)
        # # Convert to mono
        # if waveform.shape[0] > 1:
        #     waveform = waveform.mean(dim=0, keepdim=True)
        # elif waveform.ndim == 1:
        #     waveform = waveform.unsqueeze(0)
        # # Cut/pad to desired length
        # target_len = self.target_len_s * self.target_sr
        # if waveform.size(1) < target_len:
        #     waveform = torch.nn.functional.pad(waveform, (0, target_len - waveform.size(1)))
        # else:
        #     waveform = waveform[:, :target_len]
        #
        # if self.aug and random.random() < self.aug_prob:
        #     waveform = apply_augmentation(waveform=waveform, sr=self.target_sr, algorithm=self.rawboost_algo)

        if not isinstance(waveform, torch.Tensor):
            waveform = torch.from_numpy(waveform).float()

        if not isinstance(waveform, torch.Tensor):
            raise TypeError(f"Got {type(waveform)} from {audio_path}")

        sample = {
            "path": audio_path,
            "waveform": waveform,
            "speaker_id": entry["speaker_id"],
            "target_emotion": entry["target_emotion"],
            "utterance_id": entry["audio_id"],
            "label": self.label_mapping[label],
            "source": entry["generation_model"],
            "generation_type": entry["generation_type"],
            "subset": entry["subset"].lower(),
        }

        return sample

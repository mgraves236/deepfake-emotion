import os
import random

import torch
import torchaudio
from torch.utils.data import Dataset

from dataloaders.data_augmentation import apply_augmentation


class EmoFakeDataset(Dataset):
    def __init__(
        self,
        root: str,
        config: dict,
        speaker_gender_map: dict | None = None,
        source_map: dict | None = None,
        subset: str | None = None,
        aug: bool = False,
        test: str = ""
    ):
        self.root = root
        self.speaker_gender_map = speaker_gender_map or {}
        self.source_map = source_map or {}
        self.entries = []
        self.aug = aug
        self.config = config

        self.target_sr = config["audio"]["target_sr"]
        self.target_len_s = config["audio"]["target_len_s"]
        self.aug_prob = config["training"]["aug_prob"]
        self.rawboost_algo = config["training"]["rawboost_algo"]
        self.label_mapping = config["dataset_mapping"]["label_mapping"]
        self.train_lang = config["language"]["train"]
        # self.test_lang = config["language"]["test"]
        self.test_lang = test
        if self.train_lang == "both":
            self.train_lang = ["English", "Chinese"]
        elif self.train_lang == "English":
            self.train_lang = ["English"]
        elif self.train_lang == "Chinese":
            self.train_lang = ["Chinese"]

        if self.test_lang == "both":
            self.test_lang = ["English", "Chinese"]
        elif self.test_lang == "English":
            self.test_lang = ["English"]
        elif self.test_lang == "Chinese":
            self.test_lang = ["Chinese"]



        # for language in ["English", "Chinese"]:
        #     lang_dir = os.path.join(root, language)
        #
        #     for split in ["train", "dev", "test"]:
        #         if subset and split != subset:
        #             continue
        #
        #         split_dir = os.path.join(lang_dir, split)
        #         list_path = os.path.join(split_dir, "label.txt")
        #         wav_dir = os.path.join(split_dir, "wav")
        #
        #         if not os.path.exists(list_path):
        #             continue
        #
        #         with open(list_path, "r") as f:
        #             for line in f:
        #                 filename, label = line.strip().split()
        #                 self.entries.append(
        #                     {
        #                         "filename": filename,
        #                         "label": label,
        #                         "wav_dir": wav_dir,
        #                         "language": language,
        #                         "subset": split,
        #                     }
        #                 )

        # Training
        for lang in self.train_lang:
            lang_dir = os.path.join(root, lang)
            for split in ["train", "dev"]:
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
                        self.entries.append(
                            {
                                "filename": filename,
                                "label": label,
                                "wav_dir": wav_dir,
                                "language": lang,
                                "subset": split,
                            }
                        )

        # Testing
        for lang in self.test_lang:
            lang_dir = os.path.join(root, lang)
            for split in ["test"]:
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
                        self.entries.append(
                            {
                                "filename": filename,
                                "label": label,
                                "wav_dir": wav_dir,
                                "language": lang,
                                "subset": split,
                            }
                        )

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
            "speaker_id": speaker_id,
            "gender": gender,
            "source_emotion":source_emotion.lower(),
            "target_emotion": target_emotion,
            "utterance_id": utterance_id,
            "label": self.label_mapping[label],
            "source": source,
            "language": entry["language"].lower(),
            "subset": entry["subset"].lower(),
        }

        return sample

import os
import random

import torch
import torchaudio
from torch.utils.data import Dataset

from dataloaders.data_augmentation import apply_augmentation


class EmoSpoofTTSDataset(Dataset):
    def __init__(
            self,
            root: str,
            esd_root: str,
            config: dict,
            model_split: dict | None = None,
            speaker_gender_map: dict | None = None,
            subset: str | None = None,
            aug: bool = False,
    ):
        self.config = config
        raw_path = root
        root_path = os.path.expandvars(raw_path)
        self.root = root_path
        print(root_path)
        raw_path = esd_root
        esd_path = os.path.expandvars(raw_path)
        print(esd_path)
        self.esd_root = esd_path
        self.speaker_gender_map = speaker_gender_map or {}
        self.model_split = model_split
        self.entries = []
        self.aug = aug
        self.metadata_map = self.__load_wav_list__(os.path.join(self.root, "wav_list", "wav_list"))
        # Split speakers for train, dev, test
        speakers = sorted(
            [
                d
                for d in os.listdir(os.path.join(self.root, "CosyVoice", "CosyVoice"))
                if os.path.isdir(os.path.join(self.root, "CosyVoice", "CosyVoice", d))
            ]
        )
        rng = random.Random(config["training"]["rd_seed"])
        rng.shuffle(speakers)
        n_train = 4
        n_dev = 2
        train_speakers = speakers[:n_train]
        dev_speakers = speakers[n_train: n_train + n_dev]
        test_speakers = speakers[n_train + n_dev:]

        self.target_sr = self.config["audio"]["target_sr"]
        self.target_len_s = self.config["audio"]["target_len_s"]
        self.aug_prob = self.config["training"]["aug_prob"]
        self.rawboost_algo = self.config["training"]["rawboost_algo"]
        self.label_mapping = self.config["dataset_mapping"]["label_mapping"]

        subset_to_speakers = {"train": train_speakers, "dev": dev_speakers, "test": test_speakers}
        print("train ", train_speakers, " dev ", dev_speakers, " test ", test_speakers)

        for split_name, spk_list in subset_to_speakers.items():
            model_dir = model_split[split_name]
            model_path = os.path.join(self.root, model_dir, model_dir)

            for spk in spk_list:
                spk_dir = os.path.join(model_path, spk)
                if not os.path.isdir(spk_dir):
                    continue
                # Each emotion subdirectory
                for emo in os.listdir(spk_dir):

                    emo_dir = os.path.join(spk_dir, emo)
                    if not os.path.isdir(emo_dir):
                        continue
                    for filename in os.listdir(emo_dir):
                        if not filename.endswith(".wav"):
                            continue

                        esd_filename = os.path.splitext(filename)[0]
                        esd_id = esd_filename.split("t")[0]
                        esd_filename = esd_id + ".wav"
                        esd_uttr_id = esd_id.split("_")[1]
                        meta = self.metadata_map.get(esd_id, {})
                        entry = {
                            "path": os.path.join(emo_dir, filename),
                            "speaker_id": spk,
                            "gender": self.speaker_gender_map.get(spk, "-"),
                            "language": "english",
                            "subset": split_name,
                            "label": "spoof",
                            "target_emotion": emo.lower(),
                            "source_emotion": meta["source_emotion"].lower(),
                            "source": model_split[split_name].lower(),
                            "utterance_id": esd_uttr_id,
                        }

                        entry_esd = {
                            "path": os.path.join(self.esd_root, spk, emo, esd_filename),
                            "speaker_id": spk,
                            "gender": self.speaker_gender_map.get(spk, "-"),
                            "language": "english",
                            "subset": split_name,
                            "label": "bonafide",
                            "source_emotion": meta["source_emotion"].lower(),
                            "target_emotion":  meta["source_emotion"].lower(),
                            "source": "-",
                            "utterance_id": esd_uttr_id,
                        }
                        if subset is None or split_name == subset:
                            self.entries.append(entry)
                            self.entries.append(entry_esd)

    def __len__(self):
        return len(self.entries)

    def __load_wav_list__(self, wav_list_dir):
        metadata = {}
        if not os.path.isdir(wav_list_dir):
            return metadata

        for txt in os.listdir(wav_list_dir):
            if not txt.endswith(".txt"):
                continue
            with open(os.path.join(wav_list_dir, txt), "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) < 3:
                        continue
                    utt_id, transcript, src_emo = parts[0], parts[1], parts[2]
                    metadata[utt_id] = {"transcript": transcript, "source_emotion": src_emo}
        return metadata

    def __getitem__(self, idx):
        entry = self.entries[idx]
        audio_path = entry["path"]

        waveform, sr = torchaudio.load(audio_path)
        # Sample to desired target rate
        if sr != self.target_sr:
            waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.target_sr)(waveform)
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0)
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
            "waveform": waveform,
            "path": audio_path,
            "speaker_id": entry["speaker_id"],
            "gender": entry["gender"],
            "source_emotion": entry["source_emotion"],
            "target_emotion": entry["target_emotion"],
            "utterance_id": entry["utterance_id"],
            "label": self.label_mapping[entry["label"]],
            "source": entry["source"],
            "language": entry["language"],
            "subset": entry["subset"],
        }

        return sample
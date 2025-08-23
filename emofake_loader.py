import os
from torch.utils.data import Dataset

class EmoFakeDataset(Dataset):
    def __init__(self, root, speaker_gender_map=None, source_map = None, subset=None, transform=None):

        self.root = root
        self.speaker_gender_map = speaker_gender_map or {}
        self.source_map = source_map or {}
        self.transform = transform
        self.entries = []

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
        speaker_id = None
        source = None
        utterance_id = None
        source_emotion = None
        target_emotion = None
        if label == "bonafide":
            source_emotion = parts[1]
            target_emotion = None
            speaker_id = parts[0]
            source = None
            utterance_id = parts[2]
        elif label == "spoof":
            source = self.source_map.get(parts[0], None).lower()
            emotions = parts[1].split("2")
            source_emotion = emotions[0]
            target_emotion = emotions[1].lower()
            speaker_id = parts[2]
            utterance_id = parts[3]
        gender = self.speaker_gender_map.get(speaker_id, None)

        sample = {
            "path": audio_path,
            "speaker_id": speaker_id,
            "gender": gender,
            "source_emotion": source_emotion.lower(),
            "target_emotion": target_emotion,
            "utterance_id": utterance_id,
            "label": label,
            "source": source,
            "language": entry["language"].lower(),
            "subset": entry["subset"].lower()
        }

        if self.transform:
            sample = self.transform(sample)
        return sample

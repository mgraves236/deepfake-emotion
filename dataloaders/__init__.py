from torch.utils.data import Dataset

from dataloaders.emofake_loader import EmoFakeDataset
from dataloaders.emospooftts_loader import EmoSpoofTTSDataset


def get_dataset(config: dict) -> tuple[Dataset, Dataset, Dataset]:
    dataset_name = config["dataset"]["name"]

    match dataset_name:
        case "emofake":
            emofake_dir = config["emofake_dir"]
            emofake_sources = config["dataset_mapping"]["emofake_sources"]
            esd_gendermap = config["dataset_mapping"]["esd_gendermap"]

            train_dataset = EmoFakeDataset(
                root=emofake_dir,
                speaker_gender_map=esd_gendermap,
                config=config,
                source_map=emofake_sources,
                subset="train",
                aug=True,
            )
            dev_dataset = EmoFakeDataset(
                root=emofake_dir,
                speaker_gender_map=esd_gendermap,
                config=config,
                source_map=emofake_sources,
                subset="dev",
                aug=False,
            )
            test_dataset = EmoFakeDataset(
                root=emofake_dir,
                speaker_gender_map=esd_gendermap,
                config=config,
                source_map=emofake_sources,
                subset="test",
                aug=False,
            )
        case "emospooftts":
            esd_dir = config["esd_dir"]
            emospooftts_dir = config["emospooftts_dir"]
            emospooftts_split = config["dataset_mapping"]["emospooftts_split"]
            esd_gendermap = config["dataset_mapping"]["esd_gendermap"]

            train_dataset = EmoSpoofTTSDataset(
                root=emospooftts_dir,
                esd_root=esd_dir,
                config=config,
                model_split=emospooftts_split,
                speaker_gender_map=esd_gendermap,
                subset="train",
                aug=True,
            )
            dev_dataset = EmoSpoofTTSDataset(
                root=emospooftts_dir,
                esd_root=esd_dir,
                config=config,
                model_split=emospooftts_split,
                speaker_gender_map=esd_gendermap,
                subset="dev",
                aug=False,
            )
            test_dataset = EmoSpoofTTSDataset(
                root=emospooftts_dir,
                esd_root=esd_dir,
                config=config,
                model_split=emospooftts_split,
                speaker_gender_map=esd_gendermap,
                subset="test",
                aug=False,
            )
        case _:
            raise ValueError(f"Invalid dataset name: {dataset_name}")
    return train_dataset, dev_dataset, test_dataset

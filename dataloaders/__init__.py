from torch.utils.data import Dataset, ConcatDataset, DataLoader
import os
import random
from dataloaders.asv5_loader import ASV5Dataset
from dataloaders.emofake_loader import EmoFakeDataset
from dataloaders.emospooftts_loader import EmoSpoofTTSDataset
from dataloaders.asv19_dataloader import ASVSpoof2019DatasetOriginal
from dataloaders.inthewild_loader import InTheWildDataset


def get_dataset(config: dict):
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
            test_dataset_eng = EmoFakeDataset(
                root=emofake_dir,
                speaker_gender_map=esd_gendermap,
                config=config,
                source_map=emofake_sources,
                subset="test",
                aug=False,
                test="English"
            )

            test_dataset_chin = EmoFakeDataset(
                root=emofake_dir,
                speaker_gender_map=esd_gendermap,
                config=config,
                source_map=emofake_sources,
                subset="test",
                aug=False,
                test="Chinese"
            )

            test_dataset_both = EmoFakeDataset(
                root=emofake_dir,
                speaker_gender_map=esd_gendermap,
                config=config,
                source_map=emofake_sources,
                subset="test",
                aug=False,
                test="both"
            )
        case "emospooftts":
            esd_dir = config["esd_dir"]
            emospooftts_dir = config["emospooftts_dir"]
            emospooftts_split = config["dataset_mapping"]["emospooftts_split"]
            esd_gendermap = config["dataset_mapping"]["esd_gendermap"]

            # Split speakers for train, dev, test
            speakers = sorted(
                [
                    d
                    for d in os.listdir(os.path.join(emospooftts_dir, "CosyVoice", "CosyVoice"))
                    if os.path.isdir(os.path.join(emospooftts_dir, "CosyVoice", "CosyVoice", d))
                ]
            )
            rng = random.Random(config["training"]["rd_seed"])
            rng.shuffle(speakers)
            n_train = 4
            n_dev = 2
            train_speakers = speakers[:n_train]
            dev_speakers = speakers[n_train: n_train + n_dev]
            test_speakers = speakers[n_train + n_dev:]


            train_dataset = EmoSpoofTTSDataset(
                root=emospooftts_dir,
                esd_root=esd_dir,
                config=config,
                train_speakers=train_speakers,
                dev_speakers=dev_speakers,
                test_speakers=test_speakers,
                model_split=emospooftts_split,
                speaker_gender_map=esd_gendermap,
                subset="train",
                aug=True,
            )
            dev_dataset = EmoSpoofTTSDataset(
                root=emospooftts_dir,
                esd_root=esd_dir,
                config=config,
                train_speakers=train_speakers,
                dev_speakers=dev_speakers,
                test_speakers=test_speakers,
                model_split=emospooftts_split,
                speaker_gender_map=esd_gendermap,
                subset="dev",
                aug=False,
            )
            test_dataset = EmoSpoofTTSDataset(
                root=emospooftts_dir,
                esd_root=esd_dir,
                config=config,
                train_speakers=train_speakers,
                dev_speakers=dev_speakers,
                test_speakers=test_speakers,
                model_split=emospooftts_split,
                speaker_gender_map=esd_gendermap,
                subset="test",
                aug=False,
            )

        case "emodatasets":
            esd_dir = config["esd_dir"]
            emospooftts_dir = config["emospooftts_dir"]
            emospooftts_split = config["dataset_mapping"]["emospooftts_split"]
            esd_gendermap = config["dataset_mapping"]["esd_gendermap"]
            emofake_dir = config["emofake_dir"]
            emofake_sources = config["dataset_mapping"]["emofake_sources"]
            esd_gendermap = config["dataset_mapping"]["esd_gendermap"]

            train_dataset_es = EmoSpoofTTSDataset(
                root=emospooftts_dir,
                esd_root=esd_dir,
                config=config,
                model_split=emospooftts_split,
                speaker_gender_map=esd_gendermap,
                subset="train",
                aug=True,
            )
            dev_dataset_es = EmoSpoofTTSDataset(
                root=emospooftts_dir,
                esd_root=esd_dir,
                config=config,
                model_split=emospooftts_split,
                speaker_gender_map=esd_gendermap,
                subset="dev",
                aug=False,
            )
            test_dataset_es = EmoSpoofTTSDataset(
                root=emospooftts_dir,
                esd_root=esd_dir,
                config=config,
                model_split=emospooftts_split,
                speaker_gender_map=esd_gendermap,
                subset="test",
                aug=False,
            )
            train_dataset_ef = EmoFakeDataset(
                root=emofake_dir,
                speaker_gender_map=esd_gendermap,
                config=config,
                source_map=emofake_sources,
                subset="train",
                aug=True,
            )
            dev_dataset_ef = EmoFakeDataset(
                root=emofake_dir,
                speaker_gender_map=esd_gendermap,
                config=config,
                source_map=emofake_sources,
                subset="dev",
                aug=False,
            )
            test_dataset_ef = EmoFakeDataset(
                root=emofake_dir,
                speaker_gender_map=esd_gendermap,
                config=config,
                source_map=emofake_sources,
                subset="test",
                aug=False,
            )

            train_dataset = ConcatDataset([train_dataset_es, train_dataset_ef])
            dev_dataset = ConcatDataset([dev_dataset_es, dev_dataset_ef])
            test_dataset = ConcatDataset([test_dataset_es, test_dataset_ef])

        case "asv19":
            asv_dir = "/lustre/pd03/hpc-maggol5711-1756566341/datasets/ASVSpoof2019/LA/LA"
            train_dataset = ASVSpoof2019DatasetOriginal(
                path=asv_dir,
                subset="train",
            )
            dev_dataset = ASVSpoof2019DatasetOriginal(
                path=asv_dir,
                subset="val",
            )
            test_dataset = ASVSpoof2019DatasetOriginal(
                path=asv_dir,
                subset="test",
            )

        case "inthewild":
            itw_dir = "/lustre/pd03/hpc-maggol5711-1756566341/datasets/InTheWild"
            train_dataset = InTheWildDataset(
                root=itw_dir,
                config=config,
                aug=False,
            )
            dev_dataset = InTheWildDataset(
                root=itw_dir,
                config=config,
                aug=False,
            )
            test_dataset = InTheWildDataset(
                root=itw_dir,
                config=config,
                aug=False,
            )

        case "asv5":
            asv5_dir = "/lustre/pd03/hpc-maggol5711-1756566341/datasets/ASV5"
            train_dataset = ASV5Dataset(
                root=asv5_dir,
                config=config,
                aug=False,
            )
            dev_dataset = ASV5Dataset(
                root=asv5_dir,
                config=config,
                aug=False,
            )
            test_dataset = ASV5Dataset(
                root=asv5_dir,
                config=config,
                aug=False,
            )

        case _:
            raise ValueError(f"Invalid dataset name: {dataset_name}")
    if dataset_name == "emofake":
        return train_dataset, dev_dataset, test_dataset_eng, test_dataset_chin, test_dataset_both
    else:
        return train_dataset, dev_dataset, test_dataset

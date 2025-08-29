from config import emospooftts_dir, emospooftts_split, esd_dir, esd_gendermap
from torch.utils.data import DataLoader

from dataloaders.emospooftts_loader import EmoSpoofTTSDataset
from utils import get_logger

logger = get_logger("test_dataloaders")

# train_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='train')
train_dataset = EmoSpoofTTSDataset(
    root=emospooftts_dir,
    esd_root=esd_dir,
    model_split=emospooftts_split,
    speaker_gender_map=esd_gendermap,
    subset="dev",
)
logger.info("Dataset length: %d", len(train_dataset))
logger.info("First dataset item: %s", train_dataset[0])

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=False)

for batch in train_loader:
    logger.info("Batch data: %s", batch)

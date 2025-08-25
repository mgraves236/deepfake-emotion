from emofake_loader import EmoFakeDataset
from config import esd_gendermap, emofake_dir, emofake_sources, emospooftts_sources, emospooftts_dir, emospooftts_split, esd_dir
from emospooftts_loader import EmoSpoofTTSDataset
from torch.utils.data import DataLoader

# train_dataset = EmoFakeDataset(root=emofake_dir, speaker_gender_map=esd_gendermap, source_map=emofake_sources, subset='train')
train_dataset = EmoSpoofTTSDataset(root=emospooftts_dir, esd_root=esd_dir, model_split=emospooftts_split, speaker_gender_map=esd_gendermap, subset='dev')
print(len(train_dataset))
print(train_dataset[0])

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=False)

for batch in train_loader:
    print(batch)
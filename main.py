import torch
from model import EmoDeepfakeDetector
from recipes.train import train_model
from config import emo_model_name, df_model_name, dropout_v, checkpoint_path, num_epochs, rd_seed
from recipes.test import test
import os
from utils import seed_everything
from neptune_config import run


seed_everything(rd_seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmoDeepfakeDetector(emo_model_name, df_model_name, dropout_v, device).to(device)
run_id = run["sys/id"].fetch()

train_model(model, device, run)

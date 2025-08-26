import torch
from model import EmoDeepfakeDetector
from train import train_model
from config import emo_model_name, df_model_name, dropout_v


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmoDeepfakeDetector(emo_model_name, df_model_name, dropout_v).to(device)

train_model(model, device, emo_model_name, df_model_name)

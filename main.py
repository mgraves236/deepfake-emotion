import torch
from model import EmoDeepfakeDetector
from recipes.train import train_model
from config import emo_model_name, df_model_name, dropout_v, checkpoint_path, num_epochs, rd_seed
from recipes.test import test
import os
from utils import seed_everything
import neptune

run = neptune.init_run(
    project="SER/emo-deepfake",
    api_token="",
)
run_id = run["sys/id"].fetch()
seed_everything(rd_seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmoDeepfakeDetector(emo_model_name, df_model_name, dropout_v).to(device)

train_model(model, device)

last_model = model.load_state_dict(torch.load(os.path.join(checkpoint_path, f"model_epoch_{num_epochs-1}.pth"))['model_state_dict'])
last_model.eval()

best_model = model.load_state_dict(torch.load(os.path.join(checkpoint_path, f"model_best.pth"))['model_state_dict'])
best_model.eval()

test_res_last = test(last_model)
test_last_acc = test_res_last["acc"]
test_last_f1 = test_res_last["f1"]
test_last_eer = test_res_last["eer"]
test_last_loss = test_res_last["loss"]
print(f"TEST LAST MODEL \t ACC {test_last_acc} \t F1-SCORE {test_last_f1} \t EER {test_last_eer} \t LOSS {test_last_loss}")

test_res_best = test(best_model)
test_best_acc = test_res_best["acc"]
test_best_f1 = test_res_best["f1"]
test_best_eer = test_res_best["eer"]
test_best_loss = test_res_best["loss"]
print(f"TEST BEST MODEL \t ACC {test_best_acc} \t F1-SCORE {test_best_f1} \t EER {test_best_eer} \t LOSS {test_best_loss}")
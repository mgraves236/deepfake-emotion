import argparse
import os
import shutil
from pathlib import Path
from sys import flags
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml


from wandb_config import wandb_key, wandb_entity, wandb_project
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
import random
import wandb
from wandb.apis import public

import dataloaders
from model import EmoDeepfakeDetector
from recipes.test import test, test_emofake
from recipes.test_ensemble import test_ensemble, test_ensemble_ema, test_ensemble_ema_emofake
from recipes.validate import validate_one_epoch
from utils import compute_eer, get_logger, seed_everything, get_last_k_checkpoints
from datetime import datetime
import torch.multiprocessing as mp
import torch.distributed as dist

import os
os.environ["MODELSCOPE_ENDPOINT"] = "https://www.modelscope.ai"
os.environ["MODELSCOPE_PREFER_AI_SITE"] = "true"

def resolve_path(path: str) -> str:
    return os.path.expandvars(path)

logger = get_logger()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EmoDeepfakeDetector Training Script")
    parser.add_argument(
        "--config",
        dest="config_path",
        type=Path,
        default="configs/baseline.yaml",
        help="Path to the configuration YAML file (default: configs/baseline.yaml)",
    )
    return parser.parse_args()


def train_and_test_model(seed: int, model: nn.Module, device: str, run, config: dict, logger, checkpoint_path):
    seed_everything(seed)

    num_epochs = config["training"]["num_epochs"]
    save_interval = config["training"]["save_interval"]


    if config["dataset"]["name"] == "emofake":
        train_dataset, dev_dataset, test_dataset_eng, test_dataset_chin, test_dataset = dataloaders.get_dataset(config)
    else:
        train_dataset, dev_dataset, test_dataset = dataloaders.get_dataset(config)

    logger.info("Loaded dataloaders")
    logger.info("Train dataset size: %d", len(train_dataset))
    logger.info("Dev dataset size: %d", len(dev_dataset))
    logger.info("Test dataset size: %d", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        pin_memory=True
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=True
    )


    if config["dataset"]["name"] == "emofake":
        test_loader_eng = DataLoader(
            test_dataset_eng,
            batch_size=264,
            shuffle=False,
            num_workers=config["training"]["num_workers"],
            pin_memory=True
        )
        test_loader_chin = DataLoader(
            test_dataset_chin,
            batch_size=264,
            shuffle=False,
            num_workers=config["training"]["num_workers"],
            pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=264,
            shuffle=False,
            num_workers=config["training"]["num_workers"],
            pin_memory=True
        )
    else:
        test_loader = DataLoader(
            test_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=config["training"]["num_workers"],
            pin_memory=True
        )


    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=float(config["training"]["learning_rate"]), weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    best_f1 = 0.0
    print("Params:", sum(p.numel() for p in model.parameters()))

    # Training Loop
    for epoch in range(1,num_epochs+1):
        # model.df_model.train()
        model.fusion_module.train()
        model.head.train()
        num_df = sum(p.numel() for p in model.df_model.parameters() if p.requires_grad)

        num_fusion = sum(p.numel() for p in model.fusion_module.parameters() if p.requires_grad)
        num_head = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
        print("df_model: ", num_df, "fusion: ", num_fusion, "head: ", num_head)
        all_preds, all_labels, all_scores = [], [], []
        running_loss, correct, total = 0.0, 0, 0
        for index, item in enumerate(train_loader):
            waveforms, labels = item["waveform"].to(device), item["label"].to(device)
            logger.info("Processing batch %d", index)
            outputs, emb = model(waveforms)

            optimizer.zero_grad()
            loss = criterion(outputs.squeeze(dim=1), labels.float())
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = (torch.sigmoid(outputs.squeeze(dim=1)) + 0.5).int()
            correct += (preds == labels).sum()
            total += labels.numel()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(outputs.cpu().detach().numpy())

        epoch_acc = correct / total
        epoch_f1 = f1_score(all_labels, all_preds)
        epoch_eer = compute_eer(all_labels, all_scores)
        loss = running_loss / len(train_loader)

        run.log(
            {
                "train/acc": epoch_acc,
                "train/f1": epoch_f1,
                "train/eer": epoch_eer[0],
                "train/loss": loss,
                "train/lr": scheduler.get_last_lr()
            },
            step=epoch
        )

        logger.info(
            "TRAINING\t EPOCH %d \t ACC %.4f \t F1-SCORE %.4f \t EER %.4f \t LOSS %.4f",
            epoch,
            epoch_acc,
            epoch_f1,
            epoch_eer[0],
            loss,
        )

        # Validate model
        model.eval()
        val_res = validate_one_epoch(model=model, val_loader=dev_loader, criterion=criterion, device=device)
        val_acc = val_res["acc"]
        val_f1 = val_res["f1"]
        val_eer = val_res["eer"]
        val_loss = val_res["loss"]

        run.log(
            {
                "val/acc": val_acc,
                "val/f1": val_f1,
                "val/eer":val_eer[0],
                "val/loss": val_loss,
            },
            step=epoch
        )

        logger.info(
            "VALIDATION\t EPOCH %d \t ACC %.4f \t F1-SCORE %.4f \t EER %.4f \t LOSS %.4f",
            epoch,
            val_acc,
            val_f1,
            val_eer[0],
            val_loss,
        )

        run_id = wandb.run.id
        exists = os.path.exists(os.path.join(checkpoint_path, run_id))
        if not exists:
            os.makedirs(os.path.join(checkpoint_path, run_id))

        if val_f1 > best_f1:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                os.path.join(checkpoint_path, run_id, "model_best.pth"),
            )
            logger.info("Best model saved at epoch %d", epoch)

        if epoch % save_interval == 0 or epoch == num_epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                os.path.join(checkpoint_path, run_id, f"model_epoch_{epoch}.pth"),
            )
            logger.info("Model saved at epoch %d", epoch)
        scheduler.step()

    # Testing
    run_id = wandb.run.id
    checkpoint = torch.load(os.path.join(checkpoint_path, run_id, f"model_epoch_{num_epochs}.pth"))

    # model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(len(test_loader))
    start_time = datetime.now()
    test_res_last = test(model=model, test_loader=test_loader, criterion=criterion, device=device)
    end_time = datetime.now()
    ts = (end_time - start_time).total_seconds()  # total seconds difference
    m, s = divmod(ts, 60)
    logger.info("%.4f minutes and %.4f seconds", m, s)

    logger.info(test_res_last)

    checkpoint = torch.load(os.path.join(checkpoint_path, run_id, f"model_best.pth"))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    test_res_best = test(model=model, test_loader=test_loader, criterion=criterion, device=device)

    logger.info(test_res_best)
    # Testing
    checkpoint = torch.load(os.path.join(checkpoint_path, run_id, f"model_epoch_{num_epochs}.pth"))

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if config["dataset"]["name"] == "emofake":
        test_res_last = test_emofake(model=model, test_loader=test_loader,  test_loader_eng=test_loader_eng, test_loader_chin=test_loader_chin, criterion=criterion, device=device)
        logger.info(test_res_last)

    else:
        test_res_last = test(model=model, test_loader=test_loader, criterion=criterion, device=device)
        logger.info(test_res_last)

    checkpoint = torch.load(os.path.join(checkpoint_path, run_id, f"model_best.pth"))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if config["dataset"]["name"] == "emofake":
        start_time = datetime.now()
        test_res_best = test_emofake(model=model, test_loader=test_loader, test_loader_eng=test_loader_eng,
                                     test_loader_chin=test_loader_chin, criterion=criterion, device=device)
        print("samples: ", len(test_loader))
        end_time = datetime.now()
        logger.info(test_res_best)

    else:
        test_res_best = test(model=model, test_loader=test_loader, criterion=criterion, device=device)
        logger.info(test_res_best)

    # Testing ensemble
    last_k_checkpoints = get_last_k_checkpoints(
        path=checkpoint_path,
        config=config,
        run_id=run_id,
        last_epoch=num_epochs,
        k=3
    )
    if config["dataset"]["name"] == "emofake":
        test_res_ensemble_last = test_ensemble_ema_emofake(
            model=model,
            checkpoints=last_k_checkpoints,
            test_loader=test_loader,
            test_loader_eng=test_loader_eng,
            test_loader_chin=test_loader_chin,
            device=device)

        logger.info( test_res_ensemble_last)
    else:
        test_res_ensemble_last = test_ensemble_ema(
            model=model,
            checkpoints=last_k_checkpoints,
            test_loader=test_loader,
            device=device
        )
        logger.info(test_res_ensemble_last)


if __name__ == "__main__":
    args = parse_args()
    logger.info("Using config file: %s", args.config_path)

    assert args.config_path.exists(), "Config path is not valid"

    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)

    seed = config["training"]["rd_seed"]
    logger.info("Seeding everything with seed: %d", seed)

    # Log Wandb run ID
    wandb.login(key=wandb_key)

    run = wandb.init(
        entity=wandb_entity,
        project=wandb_project,
        config=config
    )
    run_id = wandb.run.id
    wandb.run.name = wandb.run.id
    logger.info("Wandb run ID: %s", run_id)

    # Create output directory and copy config
    ckpt_path = resolve_path(config["checkpoint"]["path"])
    raw_path = config["checkpoint"]["path"]
    ckpt_path = os.path.expandvars(raw_path)
    output_dir = Path(ckpt_path) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config_path, output_dir / "config.yaml")
    logger.info("Created output directory and copied config - %s", output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    emo_model_name = config["emo_model"]["name"]
    df_model_name = config["df_model"]["name"]
    fusion = config["fusion"]
    dropout_v = config["training"]["dropout_v"]

    fusion_type = config["fusion"]

    logger.info(
        "Initializing EmoDeepfakeDetector with fusion='%s, emo_model_name='%s', df_model_name='%s', dropout_v=%.3f",
        fusion,
        emo_model_name,
        df_model_name,
        dropout_v,
    )
    match df_model_name:
        case "rawnet2":
            model = EmoDeepfakeDetector(fusion=fusion_type, emo_model_name=emo_model_name, df_model_name=df_model_name, dropout_v=dropout_v, checkpoint_path=config["pretrained_checkpoints"]["rawnet2"]).to(device)
        case "rawnet2-rawboost":
            model = EmoDeepfakeDetector(fusion=fusion_type, emo_model_name=emo_model_name, df_model_name=df_model_name, dropout_v=dropout_v, checkpoint_path=config["pretrained_checkpoints"]["rawnet2-rawboost"]).to(device)
        case "wav2vec-bert-assist":
            model = EmoDeepfakeDetector(fusion=fusion_type, emo_model_name=emo_model_name, df_model_name=df_model_name, dropout_v=dropout_v,
                                checkpoint_path=config["pretrained_checkpoints"]["wav2vec-bert-assist"]).to(device)
        case "wav2vec-bert-assist-n":
            model = EmoDeepfakeDetector(fusion=fusion_type, emo_model_name=emo_model_name, df_model_name=df_model_name,
                                        dropout_v=dropout_v,
                                        checkpoint_path=config["pretrained_checkpoints"]["wav2vec-bert-assist"]).to(
                device)
        case _:
            model = EmoDeepfakeDetector(fusion=fusion_type, emo_model_name=emo_model_name, df_model_name=df_model_name, dropout_v=dropout_v).to(device)


    logger.info("Starting training and testing...")
    train_and_test_model(seed, model, device, run, config, logger, output_dir)
    logger.info("Training and testing finished.")
    run.finish()
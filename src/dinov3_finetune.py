"""
LoRA fine-tune of DINOv3-SAT on the wealth level task, then re-extract features
(adapt-then-probe). Tests whether fine-tuning the frozen encoder improves
performance or changes the conclusions.

Protocol: parameter-efficient fine-tuning (LoRA on q_proj/v_proj, the same PEFT
family Tempov uses) adapts the DINOv3-SAT RGB encoder to the wealth task; we then
re-extract the adapted CLS embeddings and run the identical SANE-F + change
pipeline on them. This isolates the effect of adapting the representation while
reusing the whole cached downstream pipeline.

Output: outputs/dinov3_ft_features.parquet (drop-in for train_uq_features
--dino-cache) + the adapter checkpoint.

Usage:
    export HF_TOKEN=hf_xxx
    python -m src.dinov3_finetune --epochs 6 --batch-size 16        # adapt + re-extract
    # then evaluate level + change on the adapted features:
    python -m src.train_uq_features --variant both --features dino+spec \
        --dino-cache outputs/dinov3_ft_features.parquet --tag dinoft
    python -m src.change_admin --source-tag dinoft \
        --level-preds outputs/metrics/featsane_both_dino+spec_dinoft_preds.parquet
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from . import config
from .dinov3_features import (DEFAULT_MODEL, DINOV3_FEATURES, IMAGENET_MEAN,
                              IMAGENET_STD, rgb_stretch)
from .evaluate import regression_metrics
from .utils import get_logger, load_npz, set_seed

log = get_logger()

FT_FEATURES = config.OUTPUT_DIR / "dinov3_ft_features.parquet"


class RGBLevelDataset(Dataset):
    def __init__(self, df, target, size, aug):
        self.df = df.reset_index(drop=True)
        self.target, self.size, self.aug = target, size, aug

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = rgb_stretch(load_npz(r["npz_path"]))          # (3,H,W) in [0,1]
        if self.aug:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
            if np.random.rand() < 0.5:
                x = x[:, ::-1, :]
        x = np.ascontiguousarray(x)
        y = float(r[self.target])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32), i


class DinoLoRARegressor(nn.Module):
    def __init__(self, model_id, token, rank, alpha):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel
        trunk = AutoModel.from_pretrained(model_id, token=token)
        if hasattr(trunk, "gradient_checkpointing_enable"):
            trunk.gradient_checkpointing_enable()
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.1,
                         target_modules=["q_proj", "v_proj"], bias="none")
        self.trunk = get_peft_model(trunk, cfg)
        self.head = nn.Linear(trunk.config.hidden_size
                              if hasattr(trunk.config, "hidden_size") else 1024, 1)
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log.info("LoRA trainable params: %.2fM", n_train / 1e6)

    def embed(self, x):
        out = self.trunk(pixel_values=x)
        return (out.pooler_output if getattr(out, "pooler_output", None) is not None
                else out.last_hidden_state[:, 0])

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


def _norm(x, device):
    return (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)


def finetune(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    token = os.environ.get("HF_TOKEN")
    index = pd.read_parquet(config.INDEX_PARQUET)
    tr = index[index.split == "train"]
    va = index[index.split == "val"]
    ym, ys = float(tr[args.target].mean()), float(tr[args.target].std() + 1e-6)

    def loader(df, shuffle):
        ds = RGBLevelDataset(df, args.target, args.size, shuffle)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, pin_memory=True,
                          drop_last=shuffle)
    tr_dl, va_dl = loader(tr, True), loader(va, False)

    model = DinoLoRARegressor(args.model, token, args.rank, args.alpha).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    @torch.no_grad()
    def evaluate(dl, df):
        model.eval()
        preds = np.zeros(len(df))
        for x, _, idx in dl:
            x = _norm(x.to(device), device)
            with torch.autocast(device_type=device.type,
                                enabled=device.type == "cuda"):
                preds[idx.numpy()] = model(x).float().cpu().numpy()
        return regression_metrics(df[args.target].values, preds * ys + ym)["r2_pearson"]

    best, best_state = -1e9, None
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        for x, y, _ in tqdm(tr_dl, desc=f"dino-ft ep{ep}/{args.epochs}"):
            x = _norm(x.to(device), device)
            y = ((y.to(device) - ym) / ys)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                loss = F.smooth_l1_loss(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item() * len(x)
        sched.step()
        vr2 = evaluate(va_dl, va)
        log.info("ep %d loss=%.4f val_r2=%.4f (%.0fs)", ep, run / len(tr),
                 vr2, time.time() - t0)
        if vr2 > best:
            best, best_state = vr2, {k: v.detach().cpu().clone()
                                     for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    torch.save(best_state, config.MODELS_DIR / "dinov3_lora_ft.pt")
    log.info("best val r2=%.4f; adapter saved", best)

    # re-extract adapted CLS features over ALL clusters
    log.info("re-extracting adapted features -> %s", FT_FEATURES)
    ds = RGBLevelDataset(index, args.target, args.size, False)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    model.eval()
    feats = np.zeros((len(index), model.head.in_features), dtype=np.float32)
    with torch.no_grad():
        for x, _, idx in tqdm(dl, desc="re-extract"):
            x = _norm(x.to(device), device)
            with torch.autocast(device_type=device.type,
                                enabled=device.type == "cuda"):
                feats[idx.numpy()] = model.embed(x).float().cpu().numpy()
    out = pd.DataFrame(feats, columns=[f"d{i}" for i in range(feats.shape[1])])
    out.insert(0, "DHSID_EA", index["DHSID_EA"].values)
    out.to_parquet(FT_FEATURES, index=False)
    log.info("wrote %d adapted embeddings -> %s", len(out), FT_FEATURES)
    log.info("NEXT: train_uq_features --dino-cache %s --tag dinoft ; then "
             "change_admin on its preds. Compare to frozen featsane 0.719 / "
             "SANE-F 0.737 and cluster-change ~0.016.", FT_FEATURES)


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA fine-tune DINOv3-SAT")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--target", default=config.TARGET)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()
    finetune(args)


if __name__ == "__main__":
    main()

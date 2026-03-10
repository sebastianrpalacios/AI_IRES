import os
import csv
import random
import argparse

import numpy as np
import pandas as pd
import scipy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler

import fm
from tqdm import trange
from sklearn.metrics import mean_absolute_error
import sys

torch.set_num_threads(8)

DNA_TO_RNA = {"A": "A", "G": "G", "C": "C", "T": "U"}

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def dna_to_rna(seq: str) -> str:
    return "".join(DNA_TO_RNA[a] for a in seq)


class RNAFMRegressor(nn.Module):

    def __init__(self, args):
        super().__init__()

        self.delta = float(args.delta)

        self.fm_model, self.alphabet = fm.pretrained.rna_fm_t12()
        self.batch_converter = self.alphabet.get_batch_converter()

        self.repr_layer = args.repr_layer

        if args.freeze_fm:
            for p in self.fm_model.parameters():
                p.requires_grad = False
        elif args.freeze_first_n_layers > 0:
            for name, p in self.fm_model.named_parameters():
                if (
                    ("embed_tokens" in name)
                    or ("embed_positions" in name)
                    or ("layers." in name and int(name.split("layers.")[1].split(".")[0]) < args.freeze_first_n_layers)
                ):
                    p.requires_grad = False

        d_in = args.embed_dim_size
        d_head = args.hidden_size if (args.hidden_size is not None and args.hidden_size != d_in) else d_in

        self.in_proj = nn.Identity()
        if d_head != d_in:
            self.in_proj = nn.Linear(d_in, d_head)

        self.dropout = nn.Dropout(args.dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_head, d_head),
            nn.ReLU(),
            nn.Linear(d_head, 1),
        )

        for m in [self.in_proj, self.mlp]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def forward(self, batch_seqs_rna, labels=None):
        device = labels.device
        batch = [(f"seq{i}", s) for i, s in enumerate(batch_seqs_rna)]
        _, _, toks = self.batch_converter(batch)     
        toks = toks.to(device)

        out = self.fm_model(toks, repr_layers=[self.repr_layer])
        reps = out["representations"][self.repr_layer]  

        pad_idx = self.alphabet.padding_idx
        cls_idx = self.alphabet.cls_idx
        eos_idx = self.alphabet.eos_idx

        valid = (toks != pad_idx) & (toks != cls_idx) & (toks != eos_idx)  
        m = valid.to(reps.dtype).unsqueeze(-1)                              

        denom = m.sum(dim=1).clamp_min(1.0)                                
        pooled = (reps * m).sum(dim=1) / denom                              

        h = self.in_proj(pooled)
        h = self.dropout(h)
        score = self.mlp(h).squeeze(-1)                                     
        
        if labels is None:
            return score     

        loss = F.huber_loss(score, labels, delta=self.delta, reduction="mean")
        return loss, score


def evaluate_loss_and_r(model, data, args, atol=1e-7, rtol=1e-6):
    model.eval()
    pred, label, seqs = [], [], []
    total_huber = 0.0
    total_n = 0

    d = float(args.delta)

    with torch.no_grad():
        for start in trange(0, len(data), args.batch_size):
            batch_dna, Y = zip(*data[start : start + args.batch_size])
            batch_rna = [dna_to_rna(s) for s in batch_dna]
            seqs.extend(batch_dna)

            Y_t = torch.tensor(Y, dtype=torch.float32, device="cuda")

            loss, score = model(batch_rna, Y_t)

            bs = len(batch_rna)
            total_huber += float(loss.item()) * bs
            total_n += bs

            pred.extend(score.tolist())
            label.extend(Y)

    pred = np.array(pred, dtype=np.float64)
    label = np.array(label, dtype=np.float64)

    huber = total_huber / max(total_n, 1)
    mae = np.mean(np.abs(pred - label))
    corr = scipy.stats.spearmanr(pred, label)[0]

    r = label - pred
    abs_r = np.abs(r)
    huber_method2 = np.mean(np.where(abs_r <= d, 0.5 * r**2, d * (abs_r - 0.5 * d)))

    mae_method2 = mean_absolute_error(label, pred)

    if not np.isclose(huber, huber_method2, atol=atol, rtol=rtol):
        raise AssertionError(f"Huber mismatch: huber={huber} vs huber_method2={huber_method2}")
    if not np.isclose(mae, mae_method2, atol=atol, rtol=rtol):
        raise AssertionError(f"MAE mismatch: mae={mae} vs mae_method2={mae_method2}")

    return huber, mae, corr, list(zip(seqs, pred, label))


def run(args, train_data, val_data, test_data, model_name="model"):
    model = RNAFMRegressor(args).cuda()

    head_params, fm_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("fm_model."):
            fm_params.append(p)
        else:
            head_params.append(p)

    param_groups = []
    if fm_params:
        param_groups.append({"params": fm_params, "lr": args.lr_fm})
    if head_params:
        param_groups.append({"params": head_params, "lr": args.lr_head})

    optimizer = torch.optim.Adam(param_groups)
    scheduler = lr_scheduler.ExponentialLR(optimizer, args.anneal_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    history = {
        "epoch": [],
        "lr_fm": [],
        "lr_head": [],
        "train_loss": [],
        "val_loss": [],
        "val_mae": [],
        "val_corr": [],
        "test_loss": [],
        "test_mae": [],
        "test_corr": [],
        "best_val_loss": [],
        "best_test_mae": [],
        "best_test_corr": [],        
    }

    best_test_mae = float("nan")
    best_test_corr = float("nan")   
    best_val_loss = float("inf")

    for e in range(args.epochs):
        model.train()
        random.shuffle(train_data)

        train_loss_sum = 0.0
        train_n = 0

        for start in trange(0, len(train_data), args.batch_size):
            batch_dna, Y = zip(*train_data[start : start + args.batch_size])
            batch_rna = [dna_to_rna(s) for s in batch_dna]
            Y_t = torch.tensor(Y, dtype=torch.float32, device="cuda")

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=args.amp):
                loss, _ = model(batch_rna, Y_t)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = len(batch_rna)
            train_loss_sum += float(loss.item()) * bs
            train_n += bs

        scheduler.step()

        train_loss = train_loss_sum / max(train_n, 1)
        val_loss, val_mae, val_corr, _ = evaluate_loss_and_r(model, val_data, args)
        test_loss, test_mae, test_corr, _ = evaluate_loss_and_r(model, test_data, args)

        lr_fm = float("nan")
        lr_head = float("nan")
        if len(optimizer.param_groups) == 1:
            lr_head = optimizer.param_groups[0]["lr"]
        else:
            if fm_params:
                lr_fm = optimizer.param_groups[0]["lr"]
                lr_head = optimizer.param_groups[-1]["lr"]
            else:
                lr_head = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {e+1:03d} | "
            f"Train loss = {train_loss:.4f} | "
            f"Val loss = {val_loss:.4f} | Val MAE = {val_mae:.4f} | Val Corr = {val_corr:.4f} | "
            f"Test loss = {test_loss:.4f} | Test MAE = {test_mae:.4f} | Test Corr = {test_corr:.4f} | "
            f"LR_fm = {lr_fm:.6g} | LR_head = {lr_head:.6g}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_test_mae = test_mae
            best_test_corr = test_corr            
            ckpt = (model.state_dict(), optimizer.state_dict(), args)
            torch.save(ckpt, os.path.join(args.save_dir, f"{model_name}_model.best"))

        history["epoch"].append(e + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(val_mae)
        history["val_corr"].append(val_corr)
        history["best_val_loss"].append(best_val_loss)
        history["test_loss"].append(test_loss)
        history["test_mae"].append(test_mae)
        history["test_corr"].append(test_corr)
        history["lr_fm"].append(lr_fm)
        history["lr_head"].append(lr_head)
        
        history["best_test_mae"].append(best_test_mae)
        history["best_test_corr"].append(best_test_corr)        

    hist_path = os.path.join(args.save_dir, f"{model_name}_history.pt")
    torch.save(history, hist_path)

    csv_path = os.path.join(args.save_dir, f"{model_name}_history.csv")
    pd.DataFrame(history).to_csv(csv_path, index=False)

    print(f"Saved history to:\n  {hist_path}\n  {csv_path}")
    print(f"Test MAE = {best_test_mae:.4f} | Test Corr = {best_test_corr:.4f}")

    return best_test_mae


if __name__ == "__main__":
    print("Fine-tune RNA-FM as a regressor with Huber loss")

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", default=None)
    parser.add_argument("--val_path", default=None)
    parser.add_argument("--test_path", default=None)
    parser.add_argument("--save_dir", default="model_ckpts")
    parser.add_argument("--multiple_models", action="store_true")
    parser.add_argument("--num_models", type=int, default=10)
    parser.add_argument("--field", default="Score")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--repr_layer", type=int, default=12)
    parser.add_argument("--embed_dim_size", type=int, default=640)
    parser.add_argument("--hidden_size", type=int, default=640)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr_fm", type=float, default=1e-5)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--anneal_rate", type=float, default=0.95)
    parser.add_argument("--clip_norm", type=float, default=1.0)
    parser.add_argument("--freeze_fm", action="store_true")
    parser.add_argument("--freeze_first_n_layers", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--delta", type=float, default=1.0)

    args = parser.parse_args()
    print(args)

    os.makedirs(args.save_dir, exist_ok=True)

    if args.train_path is None or args.val_path is None or args.test_path is None:
        raise ValueError("Must provide --train_path --val_path --test_path")

    with open(args.train_path) as f:
        reader = csv.DictReader(f, delimiter=",")
        train_rows = [row for row in reader if row[args.field] != "NA"]
        train_data = [(row["Sequence"], float(row[args.field])) for row in train_rows]

    with open(args.val_path) as f:
        reader = csv.DictReader(f, delimiter=",")
        val_rows = [row for row in reader if row[args.field] != "NA"]
        val_data = [(row["Sequence"], float(row[args.field])) for row in val_rows]

    with open(args.test_path) as f:
        reader = csv.DictReader(f, delimiter=",")
        test_rows = [row for row in reader if row[args.field] != "NA"]
        test_data = [(row["Sequence"], float(row[args.field])) for row in test_rows]

    if args.multiple_models:
        test_maes = []
        for seed in range(args.seed, args.seed + args.num_models):
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            train_data_for_seed = train_data.copy()
            random.shuffle(train_data_for_seed)

            test_maes.append(run(args, train_data_for_seed, val_data, test_data, model_name=f"seed{seed}"))

        test_maes = np.array(test_maes)
        print(f"Test MAEs across models: {np.mean(test_maes)} +/- {np.std(test_maes)}")
    else:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        random.shuffle(train_data)
        run(args, train_data, val_data, test_data, model_name="model")
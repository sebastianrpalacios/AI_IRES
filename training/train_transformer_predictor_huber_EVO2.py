import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler
import csv
import random
import numpy as np
import pandas as pd
import scipy
import argparse
import os
from tqdm import tqdm, trange
from sklearn.metrics import mean_absolute_error
import sys

from evo2 import Evo2  

torch.set_num_threads(8)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

SEQ_TO_EVO = {"A": "A", "C": "C", "G": "G", "T": "T", "U": "T"}

class SequenceModel(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.huber_loss = nn.functional.huber_loss
        self.delta = args.delta

        self.d_model = args.embed_dim_size
        self.dropout = args.dropout

        self.in_proj = nn.Identity()
        if getattr(args, "hidden_size", None) is not None and args.hidden_size != args.embed_dim_size:
            self.in_proj = nn.Linear(args.embed_dim_size, args.hidden_size)
            self.d_model = args.hidden_size

        n_heads = args.n_heads
        if self.d_model % n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({n_heads}).")

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=args.depth)

        self.MLP = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )

        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, X, label=None):
        mask = (X.norm(dim=-1) > 0)  
        padding_mask = ~mask         

        h = self.in_proj(X)                                                
        h = self.transformer_encoder(h, src_key_padding_mask=padding_mask) 

        m = mask.to(h.dtype).unsqueeze(-1)   
        denom = m.sum(dim=1).clamp_min(1.0)  
        pooled = (h * m).sum(dim=1) / denom  

        score = self.MLP(pooled).squeeze(-1)  
        if label is None:
            return score             
        loss = self.huber_loss(score, label, delta=self.delta)
        return loss, score


def evaluate_loss_and_r(model, data, embedding, args, atol=1e-7, rtol=1e-6):
    model.eval()
    pred, label, seqs = [], [], []
    total_huber = 0.0
    total_n = 0

    with torch.no_grad():
        for start in trange(0, len(data), args.batch_size):
            batch, Y = zip(*data[start : start + args.batch_size])
            L = max(len(s) for s in batch)

            X = torch.zeros(len(batch), L, args.embed_dim_size)
            for j, s in enumerate(batch):
                seqs.append(s)
                seq_evo = "".join([SEQ_TO_EVO[ch] for ch in s])
                X[j, : len(s)] = embedding[seq_evo]

            Y_t = torch.tensor(Y, dtype=torch.float32, device="cuda")
            loss, score = model(X.cuda(), Y_t)

            bs = len(batch)
            total_huber += loss.item() * bs
            total_n += bs

            pred.extend(score.tolist())
            label.extend(Y)

    pred = np.array(pred)
    label = np.array(label)

    huber = total_huber / max(total_n, 1)
    mae = np.mean(np.abs(pred - label))
    corr = scipy.stats.spearmanr(pred, label)[0]

    r = label - pred
    abs_r = np.abs(r)
    d = args.delta
    huber_method2 = np.mean(np.where(abs_r <= d, 0.5 * r**2, d * (abs_r - 0.5 * d)))
    mae_method2 = mean_absolute_error(label, pred)

    if not np.isclose(huber, huber_method2, atol=atol, rtol=rtol):
        raise AssertionError("Huber mismatch")
    if not np.isclose(mae, mae_method2, atol=atol, rtol=rtol):
        raise AssertionError("MAE mismatch")

    return huber, mae, corr, list(zip(seqs, pred, label))


def run(args, train_data, val_data, test_data, embedding=None, model_name="model"):
    model = SequenceModel(args).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = lr_scheduler.ExponentialLR(optimizer, args.anneal_rate)

    history = {
        "epoch": [],
        "lr": [],
        "train_loss": [],
        "val_loss": [],
        "val_mae": [],
        "val_corr": [],
        "best_val_loss": [],
        "test_loss": [],
        "test_mae": [],
        "test_corr": [],
        "best_test_mae": [],
        "best_test_corr": [],        
    }

    best_val_loss = float("inf")
    best_test_mae = float("nan")
    best_test_corr = float("nan")           
    test_loss, test_mae, test_corr = float("nan"), float("nan"), float("nan")
    val_loss, val_mae, val_corr = float("nan"), float("nan"), float("nan")

    for e in range(args.epochs):
        model.train()
        random.shuffle(train_data)

        train_loss_sum = 0.0
        train_n = 0

        for start in trange(0, len(train_data), args.batch_size):
            optimizer.zero_grad()
            batch, Y = zip(*train_data[start : start + args.batch_size])
            L = max(len(s) for s in batch)
            X = torch.zeros(len(batch), L, args.embed_dim_size)

            Y_t = torch.tensor(Y, dtype=torch.float32, device="cuda")

            for j, s in enumerate(batch):
                seq_evo = "".join([SEQ_TO_EVO[ch] for ch in s])
                X[j, : len(s)] = embedding[seq_evo]

            loss, _ = model(X.cuda(), Y_t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            optimizer.step()

            bs = len(batch)
            train_loss_sum += loss.item() * bs
            train_n += bs

        scheduler.step()
        train_loss = train_loss_sum / max(train_n, 1)

        val_loss, val_mae, val_corr, _ = evaluate_loss_and_r(model, val_data, embedding, args)
        test_loss, test_mae, test_corr, _ = evaluate_loss_and_r(model, test_data, embedding, args)

        print(
            f"Epoch {e+1:03d} | "
            f"Train loss = {train_loss:.4f} | "
            f"Val loss = {val_loss:.4f} | Val MAE = {val_mae:.4f} | Val Corr = {val_corr:.4f} | "
            f"Test loss = {test_loss:.4f} | Test MAE = {test_mae:.4f} | Test Corr = {test_corr:.4f} | "
            f"LR = {optimizer.param_groups[0]['lr']:.6g}"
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
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["best_val_loss"].append(best_val_loss)
        history["test_loss"].append(test_loss)
        history["test_mae"].append(test_mae)
        history["test_corr"].append(test_corr)
        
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
    print("Transformer predictor, Evo2, and Huber loss")

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", default=None)
    parser.add_argument("--val_path", default=None)
    parser.add_argument("--test_path", default=None)
    parser.add_argument("--embedding", default=None)  
    parser.add_argument("--save_dir", default="model_ckpts")
    parser.add_argument("--multiple_models", action="store_true")
    parser.add_argument("--num_models", type=int, default=10)
    parser.add_argument("--field", default="Score")
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--embed_dim_size", type=int, default=4096)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n_heads", type=int, default=16)
    parser.add_argument("--dim_feedforward", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--anneal_rate", type=float, default=0.95)
    parser.add_argument("--clip_norm", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=0.5)
    parser.add_argument("--evo2_model_name", type=str, default="evo2_1b_base")
    parser.add_argument("--evo2_layer", type=str, default="blocks.21.mlp.l3")  


    args = parser.parse_args()
    print(args)

    os.makedirs(args.save_dir, exist_ok=True)
    embedding = torch.load(args.embedding) if args.embedding is not None else None

    with open(args.train_path) as f:
        reader = csv.DictReader(f, delimiter=",")
        train_data = [row for row in reader if row[args.field] != "NA"]
        train_data = [(row["Sequence"], float(row[args.field])) for row in train_data]

    with open(args.val_path) as f:
        reader = csv.DictReader(f, delimiter=",")
        val_data = [row for row in reader if row[args.field] != "NA"]
        val_data = [(row["Sequence"], float(row[args.field])) for row in val_data]

    with open(args.test_path) as f:
        reader = csv.DictReader(f, delimiter=",")
        test_data = [row for row in reader if row[args.field] != "NA"]
        test_data = [(row["Sequence"], float(row[args.field])) for row in test_data]

    if embedding is None:
        print(f"Computing embeddings with Evo2 ({args.evo2_model_name}), layer={args.evo2_layer}")
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        print("About to load Evo2 model...", flush=True)
        evo2_model = Evo2(args.evo2_model_name)
        print("Loaded Evo2 model!", flush=True)

        embedding = {}
        all_data = train_data + val_data + test_data

        inferred_D = None

        for seq, _ in tqdm(all_data):
            seq_evo = "".join([SEQ_TO_EVO[ch] for ch in seq])

            input_ids = torch.tensor(
                evo2_model.tokenizer.tokenize(seq_evo),
                dtype=torch.int,
            ).unsqueeze(0).to(device)

            with torch.no_grad():
                _, emb_dict = evo2_model(
                    input_ids,
                    return_embeddings=True,
                    layer_names=[args.evo2_layer],
                )

            emb = emb_dict[args.evo2_layer][0].detach().cpu()

            if emb.shape[0] != len(seq_evo):
                raise RuntimeError(
                    f"Evo2 token/length mismatch: got {emb.shape[0]} tokens, expected {len(seq_evo)} for {seq_evo}"
                )

            if inferred_D is None:
                inferred_D = emb.shape[1]
                if args.embed_dim_size != inferred_D:
                    print(f"[note] Setting args.embed_dim_size from {args.embed_dim_size} -> {inferred_D} (Evo2 embedding dim)")
                    args.embed_dim_size = inferred_D
                if args.hidden_size != args.embed_dim_size:
                    pass

            embedding[seq_evo] = emb.to(torch.float16).cpu()          

    if args.multiple_models:
        test_maes = []
        for seed in range(args.seed, args.seed + args.num_models):
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            train_data_for_seed = train_data.copy()
            random.shuffle(train_data_for_seed)
            test_maes.append(
                run(
                    args,
                    train_data_for_seed,
                    val_data,
                    test_data,
                    embedding=embedding,
                    model_name=f"seed{seed}",
                )
            )

        test_maes = np.array(test_maes)
        print(f"Test MAEs across models: {np.mean(test_maes)} +/- {np.std(test_maes)}")
    else:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        random.shuffle(train_data)
        run(args, train_data, val_data, test_data, embedding=embedding)

import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import scipy.stats
from tqdm import trange
import fm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.transformer_predictor import SequenceModel

DNA_TO_RNA = {
    "A": "A", "G": "G", "C": "C", "T": "U",
    "a": "A", "g": "G", "c": "C", "t": "U"
}

def compute_metrics(pred, label, delta):
    pred = np.asarray(pred, dtype=np.float32)
    label = np.asarray(label, dtype=np.float32)

    mse = np.mean((pred - label) ** 2)
    mae = np.mean(np.abs(pred - label))

    r = label - pred
    abs_r = np.abs(r)
    huber = np.mean(np.where(abs_r <= delta, 0.5 * r**2, delta * (abs_r - 0.5 * delta)))

    spearman = scipy.stats.spearmanr(pred, label)[0]
    pearson = scipy.stats.pearsonr(pred, label)[0] if len(pred) > 1 else np.nan

    ss_res = np.sum((label - pred) ** 2)
    ss_tot = np.sum((label - np.mean(label)) ** 2)

    return mse, mae, huber, spearman, pearson


def print_metrics(name, pred, label, delta):
    mse, mae, huber, spearman, pearson = compute_metrics(pred, label, delta)

    print(f"\n{name} metrics")
    print("-" * (len(name) + 8))
    print(f"MSE:      {mse:.6f}")
    print(f"MAE:      {mae:.6f}")
    print(f"Huber:    {huber:.6f}")
    print(f"Spearman: {spearman:.6f}")
    print(f"Pearson:  {pearson:.6f}")


def load_checkpoint(ckpt_path, device):
    model_state, optimizer_state, saved_args = torch.load(ckpt_path, map_location=device)

    print("TYPE(saved_args):", type(saved_args))
    print("saved_args:", saved_args)
    if hasattr(saved_args, "__dict__"):
        print("saved_args.__dict__:", vars(saved_args))
    else:
        print("saved_args has no __dict__")

    model = SequenceModel(saved_args).to(device)
    model.load_state_dict(model_state)
    model.eval()
    return model, saved_args


def build_untrained_model(saved_args, device, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    model = SequenceModel(saved_args).to(device)
    model.eval()
    return model


def load_or_compute_embeddings(seqs, embedding_path, device):
    if embedding_path is not None:
        embedding = torch.load(embedding_path, map_location="cpu")
    else:
        embedding = {}

    missing = []
    for seq in seqs:
        seq_rna = "".join(DNA_TO_RNA[x] for x in seq)
        if seq_rna not in embedding:
            missing.append(seq)

    if len(missing) > 0:
        print("Computing missing RNA-FM embeddings...")
        fm_model, alphabet = fm.pretrained.rna_fm_t12()
        fm_model = fm_model.to(device)
        fm_model.eval()
        batch_converter = alphabet.get_batch_converter()

        with torch.no_grad():
            for seq in missing:
                seq_rna = "".join(DNA_TO_RNA[x] for x in seq)
                batch = [("RNA1", seq_rna)]
                _, _, batch_tokens = batch_converter(batch)
                batch_tokens = batch_tokens.to(device)
                results = fm_model(batch_tokens, repr_layers=[12])
                embedding[seq_rna] = results["representations"][12][0, 1:len(seq_rna) + 1].cpu()

    return embedding


def predict(model, seqs, embedding, batch_size, embed_dim_size, device):
    preds = []

    with torch.no_grad():
        for start in trange(0, len(seqs), batch_size):
            batch = seqs[start:start + batch_size]
            L = max(len(s) for s in batch)
            X = torch.zeros(len(batch), L, embed_dim_size, dtype=torch.float32)

            for j, s in enumerate(batch):
                seq_rna = "".join(DNA_TO_RNA[x] for x in s)
                X[j, :len(s)] = embedding[seq_rna]

            X = X.to(device)
            score = model(X)
            preds.extend(score.detach().cpu().numpy().tolist())

    return np.array(preds, dtype=np.float32)


def load_input_table(path):
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    if path.lower().endswith(".xlsx"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported input file type: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--embedding", default=None)
    parser.add_argument("--sequence_col", default="Sequence")
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument(
        "--compare_untrained",
        action="store_true",
        help="Also run prediction/evaluation with an untrained model."
    )
    parser.add_argument(
        "--only_untrained",
        action="store_true",
        help="Run only the untrained model, without loading trained checkpoint weights."
    )
    parser.add_argument(
        "--untrained_seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible untrained model initialization."
    )

    args = parser.parse_args()

    if args.compare_untrained and args.only_untrained:
        raise ValueError("Use either --compare_untrained or --only_untrained, not both.")

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    print(f"Using device: {device}")

    trained_model, saved_args = load_checkpoint(args.checkpoint, device)
    batch_size = args.batch_size if args.batch_size is not None else saved_args.batch_size

    df = load_input_table(args.input_csv)

    if args.sequence_col not in df.columns:
        raise ValueError(f"Missing sequence column: {args.sequence_col}")

    seqs = df[args.sequence_col].astype(str).tolist()
    embedding = load_or_compute_embeddings(seqs, args.embedding, device)

    if not args.only_untrained:
        print("\nRunning trained model...")
        trained_preds = predict(
            model=trained_model,
            seqs=seqs,
            embedding=embedding,
            batch_size=batch_size,
            embed_dim_size=saved_args.embed_dim_size,
            device=device,
        )
        df["Prediction_Trained"] = trained_preds

    if args.compare_untrained or args.only_untrained:
        print("\nRunning untrained model...")
        untrained_model = build_untrained_model(
            saved_args=saved_args,
            device=device,
            seed=args.untrained_seed,
        )

        untrained_preds = predict(
            model=untrained_model,
            seqs=seqs,
            embedding=embedding,
            batch_size=batch_size,
            embed_dim_size=saved_args.embed_dim_size,
            device=device,
        )
        df["Prediction_Untrained"] = untrained_preds

    if not args.only_untrained and not args.compare_untrained:
        df["Prediction"] = df["Prediction_Trained"]

    if args.label_col is not None and args.label_col in df.columns:
        valid = df[args.label_col].notna() & (df[args.label_col].astype(str) != "NA")
        eval_df = df.loc[valid].copy()
        labels = eval_df[args.label_col].astype(float).values

        if not args.only_untrained:
            print_metrics(
                "Trained model",
                eval_df["Prediction_Trained"].values,
                labels,
                saved_args.delta,
            )

        if args.compare_untrained or args.only_untrained:
            print_metrics(
                "Untrained model",
                eval_df["Prediction_Untrained"].values,
                labels,
                saved_args.delta,
            )

    df.to_csv(args.output_csv, index=False)
    print(f"\nSaved predictions to {args.output_csv}")


if __name__ == "__main__":
    main()
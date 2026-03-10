import os
import csv
import argparse
from tqdm import tqdm

import torch
import fm

torch.set_num_threads(8)

DNA_TO_RNA = {"A": "A", "G": "G", "C": "C", "T": "U"}

def dna_to_rna(seq: str) -> str:
    return "".join(DNA_TO_RNA[aa] for aa in seq)

def load_data(csv_path: str, field: str):
    with open(csv_path) as f:
        reader = csv.DictReader(f, delimiter=",")
        rows = [row for row in reader if row[field] != "NA"]
        data = [(row["Sequence"], float(row[field])) for row in rows]
    return data

@torch.no_grad()
def compute_embeddings_exact(all_data, device="cuda", dedup=False):

    print("Computing RNA-FM embeddings")

    embedding = {}

    fm_model, alphabet = fm.pretrained.rna_fm_t12()
    fm_model = fm_model.to(device)
    batch_converter = alphabet.get_batch_converter()
    fm_model.eval()

    if dedup:
        seen = set()

    for seq_dna, _ in tqdm(all_data):
        seq_rna = dna_to_rna(seq_dna)

        if dedup:
            if seq_rna in seen:
                continue
            seen.add(seq_rna)

        batch = [("RNA1", seq_rna)]
        _, _, batch_tokens = batch_converter(batch)
        batch_tokens = batch_tokens.to(device)

        results = fm_model(batch_tokens, repr_layers=[12])
        embedding[seq_rna] = results["representations"][12][0, 1 : len(seq_rna) + 1].cpu()

    return embedding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--val_path", required=True)
    parser.add_argument("--test_path", required=True)
    parser.add_argument("--field", default="Score")
    parser.add_argument("--save_dir", default="model_ckpts")
    parser.add_argument("--out_name", default="rna_fm_embeddings.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dedup", action="store_true", help="If set, compute each unique seq once (not in original).")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    train_data = load_data(args.train_path, args.field)
    val_data = load_data(args.val_path, args.field)
    test_data = load_data(args.test_path, args.field)

    all_data = train_data + val_data + test_data

    embedding = compute_embeddings_exact(all_data, device=args.device, dedup=args.dedup)

    out_path = os.path.join(args.save_dir, args.out_name)
    torch.save(embedding, out_path)
    print(f"Saved embeddings to: {out_path}")
    print(f"Num embeddings saved: {len(embedding)}")
    k = next(iter(embedding.keys()))
    print(f"Example key: {k}")
    print(f"Example tensor shape: {tuple(embedding[k].shape)}")  


if __name__ == "__main__":
    main()
    
    
import torch
import torch.nn as nn
import torch.nn.functional as F
import fm

DNA_TO_RNA = {"A": "A", "G": "G", "C": "C", "T": "U"}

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
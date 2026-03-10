import torch
import torch.nn as nn
from sru import SRUpp

class SequenceModel(nn.Module):

    def __init__(self, args):
        super(SequenceModel, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.encoder = SRUpp(
                args.embed_dim_size,
                args.hidden_size // 2,
                args.hidden_size // 2,
                num_layers=args.depth,
                dropout=args.dropout,
                bidirectional=True,
        )
        self.W_o = nn.Sequential(
                nn.Linear(args.hidden_size, args.hidden_size),
                nn.ReLU(),
                nn.Linear(args.hidden_size, 1)
        )
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self, S, label=None):
        mask = (S.norm(dim=-1) > 0).float()
        h, _, _ = self.encoder(
                S.transpose(0, 1),
                mask_pad=(~mask.transpose(0, 1).bool())
        )
        h = h.transpose(0, 1)  # [B, N, H]
        h = (h * mask.unsqueeze(-1)).sum(dim=1) / mask.unsqueeze(-1).sum(dim=1)
        score = self.W_o(h).squeeze(-1)
        if label is None:
            return score                
        loss = self.mse_loss(score, label)    
        return loss, score
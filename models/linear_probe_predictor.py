import torch
import torch.nn as nn

class SequenceModel(nn.Module):

    def __init__(self, args):
        super().__init__()

        self.mse_loss = nn.MSELoss()
        self.d_model = args.embed_dim_size

        self.in_proj = nn.Identity()
        if getattr(args, "hidden_size", None) is not None and args.hidden_size != args.embed_dim_size:

            self.in_proj = nn.Linear(args.embed_dim_size, args.hidden_size)
            self.d_model = args.hidden_size

        self.probe = nn.Linear(self.d_model, 1)

        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, X, label=None):

        mask = (X.norm(dim=-1) > 0)  

        h = self.in_proj(X)  

        m = mask.to(h.dtype).unsqueeze(-1)    
        denom = m.sum(dim=1).clamp_min(1.0)   
        pooled = (h * m).sum(dim=1) / denom   

        score = self.probe(pooled).squeeze(-1)  
        if label is None:
            return score            
        loss = self.mse_loss(score, label)
        return loss, score
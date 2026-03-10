import torch
import torch.nn as nn

class SequenceModel(nn.Module):

    def __init__(self, args):
        super().__init__()
        
        self.huber_loss = nn.functional.huber_loss
        self.d_model = args.embed_dim_size
        self.dropout = args.dropout
        self.delta = args.delta
        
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
        h = self.transformer_encoder(h, src_key_padding_mask = padding_mask)  
        
        m = mask.to(h.dtype).unsqueeze(-1)   
        denom = m.sum(dim=1).clamp_min(1.0)  
        pooled = (h * m).sum(dim=1) / denom  
        score = self.MLP(pooled).squeeze(-1) 
        if label is None:
            return score              
        loss = self.huber_loss(score, label, delta = self.delta)
        return loss, score

import torch
import torch.nn as nn

class SequenceModel(nn.Module):

    def __init__(self, args):
        super(SequenceModel, self).__init__()
        self.mse_loss = nn.MSELoss()

        layers = []
        in_dim = args.max_len * args.embed_dim_size
        h_dim = args.hidden_size

        layers += [nn.Linear(in_dim, h_dim), nn.ReLU(), nn.Dropout(args.dropout)]
        for _ in range(max(args.depth - 1, 0)):
            layers += [nn.Linear(h_dim, h_dim), nn.ReLU(), nn.Dropout(args.dropout)]

        layers += [nn.Linear(h_dim, 1)]
        self.mlp = nn.Sequential(*layers)

        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self, S, label=None):
        flat = S.reshape(S.size(0), -1)  
        score = self.mlp(flat).squeeze(-1) 
        if label is None:
            return score             
        loss = self.mse_loss(score, label)
        return loss, score

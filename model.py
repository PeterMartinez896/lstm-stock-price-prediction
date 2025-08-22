import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, inp_dim, hid_dim, layer_dim, dropout, output_steps):
        super(LSTM, self).__init__()
        self.hid_dim = hid_dim
        self.layer_dim = layer_dim
        self.output_steps = output_steps

        self.lstm = nn.LSTM(inp_dim, hid_dim, layer_dim, batch_first=True, dropout=dropout if layer_dim > 1 else 0)

        self.dropout = nn.Dropout(dropout)
        self.layernorm = nn.LayerNorm(hid_dim)
        self.fc = nn.Linear(hid_dim, output_steps)
    
    def forward(self, x, h0=None, c0=None):
        if h0 is None or c0 is None:
            h0 = torch.zeros(self.layer_dim, x.size(0), self.hid_dim).to(x.device)
            c0 = torch.zeros(self.layer_dim, x.size(0), self.hid_dim).to(x.device)
        out, (hn, cn) = self.lstm(x, (h0, c0))

        out = self.dropout(out[:, -1, :])  
        out = self.fc(out)
        
        return out
    

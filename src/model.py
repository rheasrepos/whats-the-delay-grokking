"""Models with size knobs for the model-size sweep.
Transformer defaults follow Nanda et al. 2023: 1 layer, 4 heads, d_model=128, d_mlp=512, ReLU, no LayerNorm,
learned positional embeddings, readout from the last ('=') position.
MLP follows Chughtai et al.: embed a and b, concatenate, hidden layer(s), unembed."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_mlp):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, bias=False, batch_first=True)
        self.mlp_in = nn.Linear(d_model, d_mlp)
        self.mlp_out = nn.Linear(d_mlp, d_model)

    def forward(self, h, mask):
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        h = h + a
        neurons = F.relu(self.mlp_in(h))
        return h + self.mlp_out(neurons), neurons


class Transformer(nn.Module):
    """n_layers=1 with defaults has Nanda et al.'s architecture. Not identical to their setup: PyTorch default init,
    trainable MLP biases, float32 loss (train.py --nanda_init matches theirs; README, Setup)."""

    def __init__(self, n_vocab, d_model=128, n_heads=4, d_mlp=512, n_layers=1, n_ctx=3):
        super().__init__()
        self.embed = nn.Embedding(n_vocab + 1, d_model)  # +1 for '=' token
        self.pos = nn.Parameter(torch.randn(n_ctx, d_model) * 0.02)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_mlp) for _ in range(n_layers)])
        self.unembed = nn.Linear(d_model, n_vocab, bias=False)
        self.n_ctx = n_ctx

    def forward(self, x, return_hidden=False):
        h = self.embed(x) + self.pos[: x.shape[1]]
        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), 1)
        for blk in self.blocks:
            h, neurons = blk(h, mask)
        logits = self.unembed(h[:, -1])
        if return_hidden:  # neurons of the LAST block at the '=' position
            return logits, dict(resid_final=h[:, -1], neurons=neurons[:, -1])
        return logits


OneLayerTransformer = Transformer  # backwards-compatible name


class MLP(nn.Module):
    def __init__(self, n_vocab, d_embed=128, d_hidden=512, n_layers=1):
        super().__init__()
        self.embed_a = nn.Embedding(n_vocab, d_embed)
        self.embed_b = nn.Embedding(n_vocab, d_embed)
        dims = [2 * d_embed] + [d_hidden] * n_layers
        self.hidden = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers)])
        self.unembed = nn.Linear(d_hidden, n_vocab, bias=False)

    def forward(self, x, return_hidden=False):
        ea, eb = self.embed_a(x[:, 0]), self.embed_b(x[:, 1])
        neurons = torch.cat([ea, eb], -1)
        for lin in self.hidden:
            neurons = F.relu(lin(neurons))
        logits = self.unembed(neurons)
        if return_hidden:
            return logits, dict(neurons=neurons)
        return logits


def make_model(kind, n_vocab, d_model=128, d_mlp=512, n_layers=1, n_heads=4):
    """Size knobs are shared across the two architectures: d_model = embedding width, d_mlp = hidden width.
    For the MLP, n_layers is the number of hidden layers."""
    if kind == "transformer":
        return Transformer(n_vocab, d_model=d_model, n_heads=n_heads, d_mlp=d_mlp, n_layers=n_layers)
    return MLP(n_vocab, d_embed=d_model, d_hidden=d_mlp, n_layers=n_layers)


def make_model_from_config(cfg, n_vocab):
    return make_model(
        cfg["model"],
        n_vocab,
        d_model=cfg.get("d_model", 128),
        d_mlp=cfg.get("d_mlp", 512),
        n_layers=cfg.get("n_layers", 1),
        n_heads=cfg.get("n_heads", 4),
    )

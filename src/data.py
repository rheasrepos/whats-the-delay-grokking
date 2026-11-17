"""All (a, b) -> a*b pairs for a group, split into train/test with a fixed fraction."""
import numpy as np
import torch


def make_dataset(group, train_frac: float, seed: int):
    n = group.n
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a, b = a.ravel(), b.ravel()
    c = group.table[a, b]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(a))
    n_train = int(train_frac * len(a))
    tr, te = perm[:n_train], perm[n_train:]

    def pack(idx):
        # tokens: [a, b, '='] with '=' = n (extra token), target = c
        x = np.stack([a[idx], b[idx], np.full(len(idx), n)], axis=1)
        return torch.tensor(x, dtype=torch.long), torch.tensor(c[idx], dtype=torch.long)

    (xtr, ytr), (xte, yte) = pack(tr), pack(te)
    return dict(x_train=xtr, y_train=ytr, x_test=xte, y_test=yte,
                idx_train=torch.tensor(tr), idx_test=torch.tensor(te))

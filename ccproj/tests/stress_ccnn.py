"""Time/memory of the patched CCNN on a random complex of a given size (no real data needed)."""
import argparse, resource, sys, time
from pathlib import Path
import numpy as np, scipy.sparse as sp, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hoa_sparse  # noqa
from topomodelx.nn.combinatorial.hmc import HMC
from common import to_torch_sparse

ap = argparse.ArgumentParser()
ap.add_argument("--n0", type=int, default=187000); ap.add_argument("--n1", type=int, default=326000)
ap.add_argument("--n2", type=int, default=12000); ap.add_argument("--cap", type=int, default=20)
ap.add_argument("--a1-deg", type=int, default=None); ap.add_argument("--a2-deg", type=int, default=None)
ap.add_argument("--d", type=int, nargs=3, default=[54, 120, 162])
ap.add_argument("--epochs", type=int, default=3)
a = ap.parse_args()
rng = np.random.default_rng(0)
n0, n1, n2 = a.n0, a.n1, a.n2
u, v = rng.integers(0, n0, n1), rng.integers(0, n0, n1)
B1 = sp.csr_matrix((np.ones(2 * n1), (np.r_[u, v], np.r_[np.arange(n1), np.arange(n1)])), shape=(n0, n1))
pr_of_edge = rng.integers(0, n2, n1)
# each 1-cell lies in ~1-2 2-cells
B2 = sp.csr_matrix((np.ones(2 * n1), (np.r_[np.arange(n1), np.arange(n1)], np.r_[pr_of_edge, rng.integers(0, n2, n1)])), shape=(n1, n2))
A0 = ((B1 @ B1.T) > 0).astype(np.float32); A0.setdiag(0); A0.eliminate_zeros()
d1g = a.a1_deg or a.cap; d2g = a.a2_deg or a.cap
k = n1 * d1g
A1 = sp.coo_matrix((np.ones(k), (np.repeat(np.arange(n1), d1g), rng.integers(0, n1, k))), shape=(n1, n1))
A1 = ((A1 + A1.T) > 0).astype(np.float32)
k2 = n2 * d2g
A2 = sp.coo_matrix((np.ones(k2), (np.repeat(np.arange(n2), d2g), rng.integers(0, n2, k2))), shape=(n2, n2))
A2 = ((A2 + A2.T) > 0).astype(np.float32)
g = [torch.randn(n0, a.d[0]), torch.randn(n1, a.d[1]), torch.randn(n2, a.d[2])]
mats = [to_torch_sparse(m) for m in (A0, A1, A2, B1, B2)]
print(f"nnz A0={A0.nnz:,} A1={A1.nnz:,} A2={A2.nnz:,} B1={B1.nnz:,} B2={B2.nnz:,}")
model = HMC([[a.d, [32] * 3, [32] * 3], [[32] * 3, [32] * 3, [64] * 3]])
head = torch.nn.Linear(64, 1)
opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=5e-3)
y = torch.randint(0, 2, (n2,)).float()
for ep in range(a.epochs):
    t0 = time.perf_counter(); opt.zero_grad()
    _, _, h2 = model(*g, *mats)
    loss = F.binary_cross_entropy_with_logits(head(h2).squeeze(1), y); loss.backward(); opt.step()
    print(f"epoch {ep}: {time.perf_counter() - t0:.1f}s  peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")

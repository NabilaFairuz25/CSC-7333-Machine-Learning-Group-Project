"""Check that hoa_sparse gives the same outputs and gradients as TopoModelX's original HMC."""
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from topomodelx.nn.combinatorial import hmc_layer as L
from topomodelx.nn.combinatorial.hmc import HMC

orig = {"hbs_f": L.HBS.forward, "hbs_a": L.HBS.attention, "hbns_a": L.HBNS.attention}


def rand_sparse(r, c, p, sym=False):
    m = (torch.rand(r, c) < p).float()
    if sym:
        m = ((m + m.T) > 0).float(); m.fill_diagonal_(0)
    m[torch.arange(r), torch.randint(0, c, (r,))] = 1.0 if not sym else m[torch.arange(r), torch.randint(0, c, (r,))]
    return m.to_sparse().coalesce()


torch.manual_seed(0)
n0, n1, n2 = 40, 60, 12
x0, x1, x2 = torch.randn(n0, 7), torch.randn(n1, 9), torch.randn(n2, 5)
A0, A1, A2 = rand_sparse(n0, n0, .1, True), rand_sparse(n1, n1, .08, True), rand_sparse(n2, n2, .3, True)
B1, B2 = rand_sparse(n0, n1, .06), rand_sparse(n1, n2, .2)
ch = [[[7, 9, 5], [8, 8, 8], [8, 8, 8]], [[8, 8, 8], [8, 8, 8], [6, 6, 6]]]
model = HMC(ch)
ref_model = copy.deepcopy(model)

out_ref = ref_model(x0, x1, x2, A0, A1, A2, B1, B2)            # original TopoModelX
sum(o.sum() for o in out_ref).backward()

import hoa_sparse  # noqa: E402,F401  apply patch
out_new = model(x0, x1, x2, A0, A1, A2, B1, B2)
sum(o.sum() for o in out_new).backward()

ok = all(torch.allclose(a, b, atol=1e-5) for a, b in zip(out_ref, out_new))
# gradients range from ~1e-7 (analytically zero: softmax is shift-invariant along a row)
# to ~1e3, so compare relative to max(|grad|, 1)
rel = [((p.grad - q.grad).norm() / max(p.grad.norm().item(), 1.0)).item()
       for p, q in zip(ref_model.parameters(), model.parameters()) if p.grad is not None]
gok = max(rel) < 1e-4   # float32 summation-order differences are ~1e-5
print("max relative gradient difference:", max(rel))
print("outputs match:", ok, "| gradients match:", gok)
print("max abs diff:", max((a - b).abs().max().item() for a, b in zip(out_ref, out_new)))
sys.exit(0 if ok and gok else 1)

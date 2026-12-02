"""Memory-safe replacement for the attention blocks of TopoModelX's HMC layer.

Why: TopoModelX 0.0.1's Higher-Order Attention blocks do not scale to our complex.
  1. HBS.forward builds a dense identity matrix, torch.eye(n_cells) (~140 GB for 187,000 0-cells).
  2. Attention weights are stored in sparse matrices and multiplied with torch.mm /
     torch.sparse.mm. Because the weights need gradients, the backward pass of those products
     builds a dense (n_target x n_source) matrix, e.g. 326,000 x 12,000 floats (15.6 GB) for B2.
  3. Index tensors are converted to Python lists on every call (very slow).

What this module does: the same computation written with gather / scatter over the list of
connections, so memory grows with the number of connections, not with n_target x n_source.
For each connection (i <- j) with neighborhood value n_ij:

    e_ij   = LeakyReLU([m_j || m_i] a)  =  LeakyReLU(m_j a[:d] + m_i a[d:])
    att_ij = softmax over j of e_ij            (or row normalisation if softmax=False)
    out_i  = phi( sum_j att_ij * n_ij * m_j )

which is what TopoModelX computes (tests/test_hoa_patch.py checks outputs and gradients
against the original on a small complex). Only m_hop = 1 is supported, the setting HMC uses.

Usage: import this module before building the model.
    import hoa_sparse  # noqa: F401
    from topomodelx.nn.combinatorial.hmc import HMC
"""
import torch
import torch.nn.functional as F
from topomodelx.nn.combinatorial import hmc_layer as L


def _group_normalize(scores, group, n, softmax):
    """Softmax (or plain normalisation) of `scores` within each group id in `group`."""
    if softmax:
        mx = torch.full((n,), float("-inf"), device=scores.device, dtype=scores.dtype)
        mx = mx.scatter_reduce(0, group, scores.detach(), reduce="amax", include_self=True)
        ex = torch.exp(scores - mx[group])               # shift does not change softmax or its gradient
    else:
        ex = scores
    den = torch.zeros(n, device=scores.device, dtype=scores.dtype).index_add(0, group, ex)
    return ex / den[group]


CHUNK = 1_000_000   # connections processed at a time (bounds temporary memory)


class _WeightedScatter(torch.autograd.Function):
    """out[i] = sum over connections (i, j) of w_ij * message[j].

    Plain autograd would keep a (n_connections x d) copy of the gathered messages for the
    backward pass (1.7 GB for 13M connections at d=32). This version keeps only w, the
    indices and `message`, and recomputes products chunk by chunk in backward.
    """

    @staticmethod
    def forward(ctx, w, rows, cols, message, n_rows):
        out = torch.zeros(n_rows, message.shape[1], device=message.device, dtype=message.dtype)
        for s in range(0, len(w), CHUNK):
            sl = slice(s, s + CHUNK)
            out.index_add_(0, rows[sl], w[sl].unsqueeze(1) * message[cols[sl]])
        ctx.save_for_backward(w, rows, cols, message)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        w, rows, cols, message = ctx.saved_tensors
        grad_w = torch.empty_like(w) if ctx.needs_input_grad[0] else None
        grad_m = torch.zeros_like(message) if ctx.needs_input_grad[3] else None
        for s in range(0, len(w), CHUNK):
            sl = slice(s, s + CHUNK)
            g = grad_out[rows[sl]]
            if grad_w is not None:
                grad_w[sl] = (g * message[cols[sl]]).sum(1)
            if grad_m is not None:
                grad_m.index_add_(0, cols[sl], w[sl].unsqueeze(1) * g)
        return grad_w, None, None, grad_m, None


def _aggregate(weights, rows, cols, message, n_rows):
    """out[i] = sum over connections (i, j) of weights * message[j]."""
    return _WeightedScatter.apply(weights, rows, cols, message, n_rows)


def _hbs_forward(self, x_source, neighborhood):
    if self.m_hop != 1:
        raise NotImplementedError("hoa_sparse supports m_hop=1 (the HMC setting)")
    N = neighborhood.coalesce()
    message = torch.mm(x_source, self.weight[0])
    n, d = message.shape
    out = torch.zeros_like(message)
    if N._nnz() > 0:
        rows, cols = N.indices()
        a = self.att_weight[0]
        # TopoModelX: s_to_s = [message[i] || message[j]] with (i, j) = indices of A_p
        e = F.leaky_relu((message @ a[:d]).squeeze(1)[rows] + (message @ a[d:]).squeeze(1)[cols],
                         negative_slope=self.negative_slope)
        att = _group_normalize(e, rows, n, self.softmax)
        out = _aggregate(att * N.values(), rows, cols, message, n)
    return self.update(out) if self.update_func is not None else out


def _hbns_forward(self, x_source, x_target, neighborhood):
    N = neighborhood.coalesce()                           # [n_target, n_source]
    s_message = torch.mm(x_source, self.w_s)              # [n_source, d_t_out]
    t_message = torch.mm(x_target, self.w_t)              # [n_target, d_s_out]
    n_t, n_s = N.shape
    msg_src = torch.zeros(n_s, t_message.shape[1], device=x_source.device)
    msg_tgt = torch.zeros(n_t, s_message.shape[1], device=x_source.device)
    if N._nnz() > 0:
        ti, si = N.indices()
        vals = N.values()
        a = self.att_weight
        ds = s_message.shape[1]
        # e (target <- source): LeakyReLU([s_j || t_i] a)
        e = F.leaky_relu((s_message @ a[:ds]).squeeze(1)[si] + (t_message @ a[ds:]).squeeze(1)[ti],
                         negative_slope=self.negative_slope)
        # f (source <- target): LeakyReLU([t_i || s_j] a_rev), a_rev as in TopoModelX
        a_rev = torch.cat([a[self.source_out_channels:], a[:self.source_out_channels]])
        dt = t_message.shape[1]
        f = F.leaky_relu((t_message @ a_rev[:dt]).squeeze(1)[ti] + (s_message @ a_rev[dt:]).squeeze(1)[si],
                         negative_slope=self.negative_slope)
        att_t = _group_normalize(e, ti, n_t, self.softmax)  # normalised over sources of each target
        att_s = _group_normalize(f, si, n_s, self.softmax)  # normalised over targets of each source
        msg_tgt = _aggregate(att_t * vals, ti, si, s_message, n_t)
        msg_src = _aggregate(att_s * vals, si, ti, t_message, n_s)
    if self.update_func is None:
        return msg_src, msg_tgt
    return self.update(msg_src, msg_tgt)


L.HBS.forward = _hbs_forward
L.HBNS.forward = _hbns_forward
PATCHED = True

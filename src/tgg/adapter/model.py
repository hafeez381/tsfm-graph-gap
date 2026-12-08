"""MaskedGAT and Adapter: one GAT layer and a scaled correction head, shared by all three variants
(Decision 7). The three variants (eq. 4, eq. 5) differ only in the mask passed to MaskedGAT."""
import torch
import torch.nn.functional as F
from torch import nn


def hop_mask(nbr: torch.Tensor, k: int) -> torch.Tensor:
    """(N, N) bool: j is within k hops of i in the graph nbr (with self-loops). Guide C24 P8."""
    eye = torch.eye(nbr.shape[-1], dtype=torch.bool, device=nbr.device)
    step = (nbr.bool() | eye).float()
    out = step
    for _ in range(k - 1):
        out = ((out @ step) > 0).float()
    return out.bool()


def masks(nbr: torch.Tensor) -> dict[str, torch.Tensor]:
    """Base (N, N) bool masks for every variant, before combine_mask adds obs and the identity.
    gat-hop2/3 (P8) read 2 and 3 hops of the symmetric road graph; gat-learned (P5) starts from all senders
    and the Adapter narrows it to its learned top-k (Adapter.learned_mask)."""
    N = nbr.shape[-1]
    eye = torch.eye(N, dtype=torch.bool, device=nbr.device)
    full = torch.ones(N, N, dtype=torch.bool, device=nbr.device)
    return {"mlp": eye, "gat": nbr.bool(), "full": full,
            "gat-hop2": hop_mask(nbr, 2), "gat-hop3": hop_mask(nbr, 3), "gat-learned": full,
            "gatv2": nbr.bool()}


def combine_mask(variant_mask: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """(N, N) variant mask and (B, N) obs -> (B, N, N): the variant mask, ANDed with obs of the
    sender, ORed with the identity (so the diagonal is always true, guide C11)."""
    B, N = obs.shape
    eye = torch.eye(N, dtype=torch.bool, device=obs.device)
    base = variant_mask.unsqueeze(0) & obs.unsqueeze(1)             # mask[b, i, j] requires obs[b, j]
    return base | eye.unsqueeze(0)


class MaskedGAT(nn.Module):
    """One multi-head GAT layer (eq. 4), dense and masked: scores for every (i, j) pair, -inf outside
    the mask, softmax over j, ELU, heads joined."""

    def __init__(self, m: int = 64, heads: int = 4, slope: float = 0.2, v2: bool = False):
        super().__init__()
        if m % heads != 0:
            raise ValueError(f"m={m} must divide evenly into heads={heads}")
        self.heads, self.head_dim = heads, m // heads
        self.W = nn.ModuleList([nn.Linear(m, self.head_dim, bias=False) for _ in range(heads)])
        self.v2 = v2
        if v2:
            # GATv2 (Brody et al. 2022), shared weights: e_ij = a^T LeakyReLU(W z_i + W z_j), i.e. W [z_i || z_j]
            # with W = [W | W]. The nonlinearity sits before a, so the neighbour ranking can depend on the
            # receiver ("dynamic" attention). One a per head: m/K fewer parameters per head than the GAT.
            self.a = nn.Parameter(torch.empty(heads, self.head_dim))
            nn.init.xavier_uniform_(self.a)
        else:
            self.a1 = nn.Parameter(torch.empty(heads, self.head_dim))
            self.a2 = nn.Parameter(torch.empty(heads, self.head_dim))
            nn.init.xavier_uniform_(self.a1)
            nn.init.xavier_uniform_(self.a2)
        self.slope = slope

    def forward(self, z: torch.Tensor, mask: torch.Tensor,
                bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """z (B, N, m), mask (B, N, N) bool (mask[b,i,j]: receiver i may read sender j), optional bias (N, N)
        added to every head's scores (P5's log learned adjacency) -> (u (B, N, m), alpha (B, K, N, N))."""
        if not mask.diagonal(dim1=-2, dim2=-1).all():
            raise AssertionError("the diagonal must always be in the mask (a receiver always reads itself)")
        outs, alphas = [], []
        for k in range(self.heads):
            Wz = self.W[k](z)                                       # (B, N, head_dim)
            if self.v2:                                             # (B, N, N, head_dim) per head, then a^T
                e = (F.leaky_relu(Wz.unsqueeze(2) + Wz.unsqueeze(1), self.slope) * self.a[k]).sum(-1)
            else:
                e_i = (Wz * self.a1[k]).sum(-1, keepdim=True)        # (B, N, 1)
                e_j = (Wz * self.a2[k]).sum(-1, keepdim=True)        # (B, N, 1)
                e = F.leaky_relu(e_i + e_j.transpose(-1, -2), self.slope)   # (B, N, N), e[b, i, j]
            if bias is not None:
                e = e + bias
            e = e.masked_fill(~mask, float("-inf"))
            alpha = torch.softmax(e, dim=-1)
            outs.append(F.elu(torch.bmm(alpha, Wz)))
            alphas.append(alpha)
        return torch.cat(outs, dim=-1), torch.stack(alphas, dim=1)


class Adapter(nn.Module):
    """Frozen cached h -> z = W_p h + b_p -> masked GAT -> scaled correction added to y0 (eq. 5).
    forward(h: [B,N,d] fp16, y0: [B,N,H], s: [B,N], mask: [B,N,N] bool) -> (yhat: [B,N,H], alpha)."""

    def __init__(self, d: int = 512, m: int = 64, heads: int = 4, H: int = 12, layers: int = 1, n_extra: int = 0,
                 n_nodes: int = 0, topk: int = 10, emb: int = 10, gatv2: bool = False):
        super().__init__()
        if layers not in (1, 2):
            raise NotImplementedError("one GAT layer (Decision 7), or two for guide Ablation 1")
        self.Wp = nn.Linear(d, m)
        self.gat = MaskedGAT(m, heads, v2=gatv2)
        self.Wg = nn.Linear(m, H)
        nn.init.zeros_(self.Wg.weight)
        nn.init.zeros_(self.Wg.bias)
        # P1 (guide C24): an extra input c (B, N, n_extra) enters z as W_c c; created last, so with
        # n_extra = 0 the parameters and their initial values are exactly those of job J12.
        self.Wc = nn.Linear(n_extra, m, bias=False) if n_extra else None
        # P5 (guide C24): learned adjacency A = softmax(ReLU(E1 E2^T)), E1, E2 in R^{N x emb} (Graph WaveNet's
        # form). Each receiver reads its top-k senders under A plus itself, and log A_ij is added to the
        # attention scores, so alpha_ij is proportional to A_ij exp(e_ij) and E1, E2 get gradients.
        if n_nodes:
            self.E1 = nn.Parameter(torch.randn(n_nodes, emb))
            self.E2 = nn.Parameter(torch.randn(n_nodes, emb))
            self.topk = min(topk, n_nodes - 1)
        else:
            self.E1 = self.E2 = None
        # Ablation 1: a second GAT layer on the same mask reads two hops (m^2 + 2m = 4,224 more parameters).
        self.gat2 = MaskedGAT(m, heads) if layers == 2 else None

    def learned_logits(self) -> torch.Tensor:
        """(N, N) log A, A = softmax over senders of ReLU(E1 E2^T)."""
        return torch.log_softmax(F.relu(self.E1 @ self.E2.T), dim=-1)

    def learned_mask(self, logits: torch.Tensor | None = None) -> torch.Tensor:
        """(N, N) bool: each row's top-k senders other than itself under A, plus itself (k + 1 per row)."""
        logits = self.learned_logits() if logits is None else logits
        N = logits.shape[0]
        eye = torch.eye(N, dtype=torch.bool, device=logits.device)
        idx = logits.detach().masked_fill(eye, float("-inf")).topk(self.topk, dim=-1).indices
        return torch.zeros_like(eye).scatter_(1, idx, True) | eye

    def forward(self, h: torch.Tensor, y0: torch.Tensor, s: torch.Tensor,
                mask: torch.Tensor, c: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if (c is None) != (self.Wc is None):
            raise ValueError("pass c exactly when the adapter was built with n_extra > 0")
        z = self.Wp(h.float())
        if c is not None:
            z = z + self.Wc(c)
        bias = None
        if self.E1 is not None:
            bias = self.learned_logits()
            mask = mask & self.learned_mask(bias)
        u, alpha = self.gat(z, mask, bias)
        if self.gat2 is not None:
            u, alpha = self.gat2(u, mask, bias)                     # alpha: the last layer's weights
        return y0 + s.unsqueeze(-1) * self.Wg(u), alpha

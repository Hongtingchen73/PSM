"""Scaled stereographic coordinates and centered PPCA sufficient statistics."""

import math

import torch


def unit(x):
    x = torch.as_tensor(x, dtype=torch.float64, device='cpu')
    norm = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(x).all() or (norm <= 0).any():
        raise ValueError('Features must be finite nonzero vectors')
    return x / norm


def projection_parts(z, anchor):
    """Return numerator and denominator; ||z+mu||²/2 avoids 1+dot cancellation."""
    # Project z+mu instead of z to retain tiny tangent components near -mu.
    plus = z + anchor
    denominator = plus.square().sum(-1) / 2
    numerator = 2 * (plus - (plus @ anchor).unsqueeze(-1) * anchor)
    return numerator, denominator


def stereographic(z, anchor):
    numerator, denominator = projection_parts(z, anchor)
    if (denominator == 0).any():
        raise ValueError('Training coordinate lies at the anchor antipode; single-center model is undefined')
    return numerator / denominator.unsqueeze(-1)


def inverse_stereographic(v, anchor):
    r2 = v.square().sum(-1, keepdim=True)/4
    return ((1-r2)*anchor + v)/(1+r2)


def log_inverse_jacobian(z, anchor):
    _, denominator = projection_parts(z, anchor)
    return (z.shape[-1]-1) * (math.log(2) - denominator.log())


def quadratic(residual, basis, rho):
    """Stable r'A^-1 r = ||r_perp||² + sum_j (b_j'r)²/rho_j."""
    projected = residual @ basis
    perpendicular = residual - projected @ basis.T
    return perpendicular.square().sum(-1) + (projected.square()/rho).sum(-1)


@torch.no_grad()
def fit_geometry(features, text, *, K=8, variance_floor=1e-6, anchor_tolerance=1e-8):
    x, text = unit(features), unit(text)
    if x.ndim != 2 or not len(x) or x.shape[1] < 2 or text.shape != (x.shape[1],):
        raise ValueError('Expected nonempty N x d features, d>=2, and one d-dimensional text prototype')
    if type(K) is not int or K < 0 or not math.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError('K must be nonnegative and variance_floor positive')
    n, d = x.shape
    p = d-1
    empirical = x.mean(0)
    fallback = empirical.norm().item() < anchor_tolerance
    anchor = text.clone() if fallback else unit(empirical)
    v = stereographic(x, anchor)
    mean = v.mean(0)
    centered = v-mean
    # Keep all arithmetic in the p-dimensional tangent plane, represented in R^d.
    centered -= (centered @ anchor).unsqueeze(-1)*anchor
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    eigen = singular.square()/n
    tolerance = (singular[0] * max(n, d) * torch.finfo(x.dtype).eps).item()
    rank = int((singular > tolerance).sum()) if singular[0] > 0 else 0
    k = min(K, n-2, p-1, rank) if n >= 3 else 0
    basis = vh[:k].T.contiguous()
    trace = centered.square().sum().item()/n
    sigma2 = max(variance_floor, (trace-eigen[:k].sum().item())/(p-k))
    rho = (eigen[:k]/sigma2).clamp_min(1)
    scatter = quadratic(centered, basis, rho).sum().item()
    return {'anchor': anchor, 'basis': basis, 'rho': rho, 'empirical_mean': mean,
            'scatter_q': scatter, 'mean_q': quadratic(mean, basis, rho).item(),
            'n': n, 'p': p, 'sigma2': sigma2, 'trace': trace, 'eigenvalues': eigen[:k],
            'anchor_fallback': fallback, 'variance_floor_active': sigma2 == variance_floor,
            'max_coordinate_norm': v.norm(dim=-1).max().item()}

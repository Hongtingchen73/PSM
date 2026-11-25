"""Conditional empirical-Bayes class memories and all-class spherical scores."""

import copy
import math

import torch

from .geometry import projection_parts, quadratic, unit

VARIANTS = ('fused', 'visual', 'text', 'g0', 'g1', 'ml', 'no_jacobian')


def posterior_memory(geometry, text, class_id, *, alpha0, kappa0, beta0):
    if not (math.isfinite(alpha0) and alpha0 > 1 and math.isfinite(kappa0) and kappa0 > 0
            and math.isfinite(beta0) and beta0 > 0):
        raise ValueError('Proper prior requires alpha0>1, kappa0>0, beta0>0')
    n, p = geometry['n'], geometry['p']
    kappa = kappa0+n
    result = copy.deepcopy(geometry)
    result.update(class_id=str(class_id), text=unit(text), mean=n*geometry['empirical_mean']/kappa,
                  kappa=kappa, alpha=alpha0+n*p/2,
                  beta=beta0+geometry['scatter_q']/2+kappa0*n/(2*kappa)*geometry['mean_q'])
    return result


@torch.no_grad()
def class_log_density(features, memory, variant='t1'):
    if variant not in ('t1','fused','visual','g0','g1','ml','no_jacobian'):
        raise ValueError(f'Unknown density variant: {variant}')
    raw = torch.as_tensor(features, dtype=torch.float64, device='cpu')
    exact_pole = (raw == -memory['anchor']).all(-1)
    z = unit(raw)
    numerator, denominator = projection_parts(z, memory['anchor'])
    exact_pole |= denominator == 0
    # The exact point has zero surface measure; this convention keeps softmax defined.
    safe = torch.where(exact_pole, torch.ones_like(denominator), denominator)
    mean = memory['empirical_mean'] if variant == 'ml' else memory['mean']
    residual_numerator = numerator - safe.unsqueeze(-1)*mean
    q_num = quadratic(residual_numerator, memory['basis'], memory['rho'])
    logq = q_num.log()-2*safe.log()
    p, alpha, beta, kappa = memory['p'], memory['alpha'], memory['beta'], memory['kappa']
    logdet = memory['rho'].log().sum()
    if variant in ('g0','g1','ml'):
        scale = memory['sigma2'] if variant == 'ml' else beta/(alpha-1)
        if variant == 'g1':
            scale *= 1+1/kappa
        result = -.5*(p*math.log(2*math.pi*scale)+logdet+torch.exp(logq-math.log(scale)))
    else:
        nu, gamma = 2*alpha, beta/alpha*(1+1/kappa)
        normalizer = math.lgamma((nu+p)/2)-math.lgamma(nu/2)-p/2*math.log(nu*math.pi*gamma)-logdet/2
        result = normalizer-(nu+p)/2*torch.logaddexp(torch.zeros_like(logq), logq-math.log(nu*gamma))
    if variant != 'no_jacobian':
        result += p*(math.log(2)-safe.log())
    # Gaussian tails can underflow before the exact pole; saturate log scores only.
    return torch.where(exact_pole, torch.full_like(result, -1e300), result.clamp_min(-1e300))


class PASM:
    """Append-only class states. Lexical stable class IDs determine ties, not arrival."""

    def __init__(self, *, a=1., b=1.):
        if not math.isfinite(a) or a <= 0 or not math.isfinite(b) or b < 0:
            raise ValueError('Fusion requires finite a>0 and b>=0')
        self.a, self.b = float(a), float(b)
        self.memories = {}

    @property
    def class_ids(self):
        return sorted(self.memories)

    def append(self, memory):
        name = memory['class_id']
        if name in self.memories:
            raise ValueError(f'Duplicate class memory: {name}')
        if self.memories and memory['p'] != next(iter(self.memories.values()))['p']:
            raise ValueError('Class dimensions differ')
        self.memories[name] = copy.deepcopy(memory)

    def components(self, features, variant='t1'):
        if not self.memories:
            raise ValueError('Cannot predict without class memories')
        z = unit(features)
        # Preserve the original exact antipode before density's own normalization.
        visual = torch.stack([class_log_density(features, self.memories[c], variant) for c in self.class_ids], -1)
        text = torch.stack([z @ self.memories[c]['text'] for c in self.class_ids], -1)
        return visual, text

    def scores(self, features, variant='fused'):
        if variant not in VARIANTS:
            raise ValueError(f'Unknown prediction variant: {variant}')
        if variant == 'text':
            z = unit(features)
            return torch.stack([z @ self.memories[c]['text'] for c in self.class_ids], -1)
        visual, text = self.components(features, 't1' if variant in ('fused','visual') else variant)
        # Mechanism ablations are all visual-only, as required in section 6.4.
        return self.a*visual+self.b*text if variant == 'fused' else visual

    def memory_bytes(self):
        return sum(v.numel()*v.element_size() if torch.is_tensor(v) else 8
                   for memory in self.memories.values() for v in memory.values() if not isinstance(v, str))

    def state_dict(self):
        return copy.deepcopy({'a': self.a, 'b': self.b, 'memories': self.memories})

    @classmethod
    def from_state_dict(cls, state):
        model = cls(a=state['a'], b=state['b'])
        for memory in state['memories'].values():
            model.append(memory)
        return model

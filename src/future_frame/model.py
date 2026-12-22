"""Small RGB state estimator + shared dynamics + predicted-state image prefix.

P-BASE and P-PHYS have identical parameters and inference. Only their loss differs.
No ground-truth state, camera, mask or contact flag enters forward().
"""
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint


class StateDynamics(nn.Module):
    def __init__(self, hidden_size, width=128, slots=10):
        super().__init__()
        self.slots = slots
        self.encoder = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, width, 3, 2, 1), nn.GELU())
        self.coordinate = nn.Linear(3, width)
        self.queries = nn.Parameter(torch.randn(1, slots, width)*.02)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.history_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 19))
        self.relations = nn.MultiheadAttention(width, 4, batch_first=True)
        self.state_embed = nn.Linear(6, width)
        self.dynamics = nn.Sequential(nn.Linear(width*2+7, width), nn.GELU(), nn.Linear(width, 6))
        self.prefix = nn.Sequential(nn.Linear(8, width), nn.GELU(), nn.Linear(width, hidden_size))

    def forward(self, rgb, times):
        b, k, c, h, w = rgb.shape
        if k != 3 or times.shape != (b, 5):
            raise ValueError('Expected RGB history K=3 and five requested timestamps')
        features = self.encoder(rgb.reshape(b*k, c, h, w))
        hh, ww = features.shape[-2:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, hh, device=rgb.device),
                                torch.linspace(-1, 1, ww, device=rgb.device), indexing='ij')
        xy = torch.stack((xx, yy), -1).reshape(1, 1, hh*ww, 2).expand(b, k, -1, -1)
        tt = times[:, :k, None, None].expand(b, k, hh*ww, 1)
        positions = self.coordinate(torch.cat((xy, tt), -1))
        features = features.flatten(2).transpose(1, 2).reshape(b, k, hh*ww, -1)
        memory = (features + positions).flatten(1, 2)
        latent, _ = self.attention(self.queries.expand(b, -1, -1), memory, memory, need_weights=False)
        raw = self.history_head(latent)
        history = raw[..., :18].reshape(b, self.slots, 3, 6)
        existence = raw[..., 18]
        state, future = history[:, :, -1], []
        for i in range(2):
            dt = (times[:, 3+i] - times[:, 2+i])[:, None, None].expand(b, self.slots, 1)
            embedded = self.state_embed(state)
            interaction, _ = self.relations(embedded, embedded, embedded, need_weights=False)
            delta = self.dynamics(torch.cat((latent, interaction, state, dt), -1))
            # Independent learned position/velocity changes; residual losses are nontrivial.
            state = state + delta*dt
            future.append(state)
        future = torch.stack(future, 2)
        requested = times[:, None, 3:, None].expand(b, self.slots, 2, 1)
        presence = existence.sigmoid()[:, :, None, None].expand(b, self.slots, 2, 1)
        prefix = .02*torch.tanh(self.prefix(torch.cat((future, presence, requested), -1)))
        return dict(history=history, future=future, existence=existence,
                    prefix=prefix.transpose(1, 2).flatten(1, 2))


def residuals(states, times, no_contact, freeflight):
    """states [objects,3,6]: history cutoff and two future states, SI units."""
    dt = times.diff()[None, :, None]
    p, v = states[..., :3], states[..., 3:]
    kinematic = ((p[:, 1:]-p[:, :-1])/dt - (v[:, 1:]+v[:, :-1])/2)/5
    acceleration = (v[:, 1:]-v[:, :-1])/dt
    # Kubric Scene default, verified against MOVi-A free-flight annotations.
    gravity = states.new_tensor([0., 0., -10.])
    masked = lambda value, mask: (value.square().mean(-1)*mask).sum()/mask.sum().clamp_min(1)
    return masked(kinematic, no_contact), masked((acceleration-gravity)/10., freeflight)


def supervised_loss(output, labels, times):
    # Batch size one by explicit pilot protocol. Matching uses history only.
    hist, fut, existence = output['history'][0].float(), output['future'][0].float(), output['existence'][0].float()
    target = labels['states'].float()
    visible = labels['history_visible'].bool()
    target = target[visible]
    if not len(target):
        raise ValueError('No object visible in history')
    cost = (hist.detach()[:, None, :, :3]-target[None, :, :3, :3]).square().mean((2, 3))
    pred_index, target_index = linear_sum_assignment(cost.float().cpu().numpy())
    pi = torch.as_tensor(pred_index, device=hist.device)
    ti = torch.as_tensor(target_index, device=hist.device)
    presence = torch.zeros_like(existence)
    presence[pi] = 1
    aligned = torch.cat((hist[pi], fut[pi]), 1)
    state_loss = F.smooth_l1_loss(aligned/5, target[ti]/5) + .1*F.binary_cross_entropy_with_logits(existence, presence)
    kin, grav = residuals(aligned[:, 2:], times[0, 2:], labels['no_contact'][visible][ti].float(),
                          labels['freeflight'][visible][ti].float())
    return state_loss, kin, grav


def insert_prefix(embeddings, labels, prefix, at):
    embeddings = torch.cat((embeddings[:, :at], prefix.to(embeddings.dtype), embeddings[:, at:]), 1)
    ignored = labels.new_full((labels.shape[0], prefix.shape[1]), -100)
    return embeddings, torch.cat((labels[:, :at], ignored, labels[:, at:]), 1)


def chunked_ce(hidden, labels, head, chunk=128):
    """Exact full-vocabulary CE without materializing logits for historical tokens."""
    valid = labels[:, 1:] != -100
    states, targets = hidden[:, :-1][valid], labels[:, 1:][valid]
    if not len(targets):
        raise ValueError('No future image targets')
    loss = states.sum()*0
    def piece(h, t):
        return F.cross_entropy(head(h).float(), t, reduction='sum')
    for i in range(0, len(targets), chunk):
        h, t = states[i:i+chunk], targets[i:i+chunk]
        loss = loss + (checkpoint(piece, h, t, use_reentrant=False) if torch.is_grad_enabled() else piece(h, t))
    return loss/len(targets)

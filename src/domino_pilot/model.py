"""Spatial visual latents, learned passive evolution, baseline-preserving gate.

These latents are image features, not calibrated physical states. No force,
mass, gravity or contact-law claim is made without verified state supervision.
"""
import torch
from torch import nn
from torch.nn import functional as F


class GatedDynamics(nn.Module):
    def __init__(self, hidden_size, channels=64, width=128):
        super().__init__()
        self.register_buffer('feature_index', torch.linspace(0,hidden_size-1,channels).long())
        self.encoder=nn.Sequential(nn.Conv2d(channels*3,width,3,padding=1),nn.GELU(),nn.Conv2d(width,width,3,padding=1),nn.GELU())
        self.dynamics=nn.Sequential(nn.Conv2d(width+channels+1,width,3,padding=1),nn.GELU(),nn.Conv2d(width,channels,3,padding=1))
        self.readout=nn.Sequential(nn.Flatten(1),nn.Linear(channels*8*8,128),nn.GELU(),nn.Linear(128,hidden_size))
        self.gate=nn.Parameter(torch.zeros(()))
        self.gate_max=.1

    def features(self, embedding, codes):
        # Frozen visual embedding coordinates give a non-collapsing reference.
        with torch.no_grad():
            x=embedding(codes).float().index_select(-1,self.feature_index)
            b,k,n,c=x.shape
            if n!=1024:raise ValueError('Expected 32x32 VQ grid')
            x=F.layer_norm(x,(c,)).reshape(b*k,32,32,c).permute(0,3,1,2)
            return F.avg_pool2d(x,4).reshape(b,k,c,8,8).detach()

    def forward(self, history, times):
        b,k,c,h,w=history.shape
        if k!=3 or times.shape!=(b,5):raise ValueError('Three history and two requested times required')
        context=self.encoder(history.flatten(1,2))
        state=history[:,-1]
        states=[]
        for i in range(2):
            dt=(times[:,3+i]-times[:,2+i])[:,None,None,None].expand(b,1,h,w)
            state=state+self.dynamics(torch.cat((context,state,dt),1))*dt
            states.append(state)
        future=torch.stack(states,1)
        raw=self.readout(future.flatten(0,1)).reshape(b,2,-1)
        residual=raw.float()/raw.float().square().mean(-1,keepdim=True).add(1e-8).sqrt()
        return dict(future=future, residual=residual, gate=self.gate_max*torch.tanh(self.gate))


def condition_embeddings(embeddings, prediction, positions, frame_indices=None):
    """No added tokens or position changes. gate=0 exactly preserves embeddings."""
    result=embeddings.clone()
    frames=list(range(len(positions))) if frame_indices is None else frame_indices
    for pos,frame in zip(positions,frames):
        original=embeddings[:,pos]
        scale=original.detach().float().square().mean(-1,keepdim=True).sqrt()
        delta=(prediction['gate']*prediction['residual'][:,frame]*scale).to(original.dtype)
        result[:,pos]=original+delta
    return result


def consistency_loss(prediction, history, target):
    """Supervised future visual-feature and temporal-difference consistency.

    Targets are loss-only, detached frozen VQ features. This is not a physical-law residual.
    """
    future=prediction['future'].float();target=target.detach().float();last=history[:,-1:].float()
    pred_delta=torch.diff(torch.cat((last,future),1),dim=1)
    target_delta=torch.diff(torch.cat((last,target),1),dim=1)
    # Same Dominoes content rows in the 32x32 VQ grid; area pooling to 8x8.
    valid=future.new_zeros(1,1,32,32);valid[:,:,7:25]=1
    valid=F.avg_pool2d(valid,4)[:,None]
    # Prevent static/background dominance without making RGB change a physics label.
    activity=target_delta.square().mean(2,keepdim=True).sqrt().detach()
    weights=valid*(1+activity.clamp(max=1))
    def weighted(value):
        return (value.mean(2,keepdim=True)*weights).sum()/weights.expand(future.shape[0],2,1,8,8).sum().clamp_min(1)
    feature=weighted(F.smooth_l1_loss(future,target,reduction='none'))
    temporal=weighted(F.smooth_l1_loss(pred_delta,target_delta,reduction='none'))
    return feature+.5*temporal,feature,temporal

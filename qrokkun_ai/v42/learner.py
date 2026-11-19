"""v40 GAE and unchanged v31 .65 hard/.35 soft CE + .3 PPO backend."""
import torch
from qrokkun_ai.v40.learner import assemble_batch
from qrokkun_ai.v31.core import train

@torch.no_grad()
def add_targets(batch, teacher):
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError('teacher must be frozen and eval')
    logits=teacher.forward_policy(batch['player'],batch['bullets'],batch['pad']).logits.detach()
    if logits.shape!=(batch['player'].shape[0],9) or not torch.isfinite(logits).all():
        raise ValueError('finite nine-way teacher policy required')
    batch['expert_logits']=logits
    batch['expert_actions']=logits.argmax(-1).detach()
    return batch

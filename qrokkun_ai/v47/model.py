"""Exact PlayerV35 architecture, with parameter-free learner input hook."""
from torch.distributions import Categorical
from qrokkun_ai.v35.model import PlayerV35

class PlayerV47(PlayerV35):
    def precompute_inputs(self, player, bullets, pad):
        feat = self.features(player, bullets, pad)
        return feat, feat.new_empty((feat.shape[0], 0))

    def forward_from_precomputed(self, player, features, pad, unused):
        return (Categorical(logits=self.policy_head(self.policy_body(features))),
                self.value_head(self.value_body(features)).squeeze(-1))

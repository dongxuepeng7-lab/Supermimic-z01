"""Portable inference for the pinned SuperMimic GenCoord motion-only rep_state actor."""

import torch
from torch import nn


def features(state, q_target, qd_target, rotation_target):
    pos, rot, vel, ang, q, qd = state
    rt = rot.transpose(-1, -2)
    proprio = torch.cat(
        (
            pos[:, 2:3],
            -rot[:, 2],
            (rt @ vel.unsqueeze(-1)).squeeze(-1),
            (rt @ ang.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        -1,
    )
    relative = rt[:, None] @ rotation_target
    goal = torch.cat(
        (torch.cat((q_target, qd_target), -1).flatten(1), relative[..., :2].flatten(1)),
        -1,
    )
    return proprio, goal


def mlp(inputs, widths, outputs):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(inputs, width), nn.LayerNorm(width), nn.GELU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class OfficialPolicy(nn.Module):
    def __init__(self, payload, device):
        super().__init__()
        self.encoder = mlp(580, payload["widths"], payload["latent"])
        self.decoder = mlp(62 + payload["latent"], payload["widths"], 26)
        self.encoder.load_state_dict(payload["encoder"])
        self.decoder.load_state_dict(payload["decoder"])
        for name in ("obs_mean", "obs_scale", "goal_mean", "goal_scale"):
            self.register_buffer(name, payload[name])
        self.to(device).eval()

    def forward(self, proprio, goal):
        z = self.encoder((goal - self.goal_mean) / self.goal_scale).tanh()
        obs = (proprio - self.obs_mean) / self.obs_scale
        return self.decoder(torch.cat((z, obs), dim=-1))

    def predict(self, state, frames, motion):
        idx = frames[:, None] + 5 * torch.arange(10, device=frames.device)
        idx = torch.minimum(idx, motion.clip_end[motion.clip_id[frames]][:, None])
        return self(*features(state, motion.q[idx], motion.qd[idx], motion.root_R[idx]))


class NextFramePolicy(OfficialPolicy):
    """Upstream network with the next joint target added in raw action units."""

    format_name = "supermimic_z01_next_frame_v1"

    def __init__(self, payload, device):
        super().__init__(payload, device)
        self.register_buffer("offset", payload["action_offset"].to(device))
        self.register_buffer("scale", payload["action_scale"].to(device))

    def forward(self, proprio, goal, next_q):
        return super().forward(proprio, goal) + (next_q - self.offset) / self.scale

    def predict(self, state, frames, motion):
        ends = motion.clip_end[motion.clip_id[frames]]
        idx = torch.minimum(
            frames[:, None] + 5 * torch.arange(10, device=frames.device), ends[:, None]
        )
        p, g = features(state, motion.q[idx], motion.qd[idx], motion.root_R[idx])
        return self(p, g, motion.q[torch.minimum(frames + 1, ends)])


def make_actor(ck, env):
    """Adapt the recorded, stateless next-frame policy to the IV-G evaluator."""
    if ck["format"] != NextFramePolicy.format_name:
        raise ValueError("Expected an aligned next-frame export")
    actor = NextFramePolicy(ck, env.f.device).eval().requires_grad_(False)

    @torch.no_grad()
    def predict():
        return actor.predict(env.state(), env.f, env.motion)

    predict.branch_state = ()
    return predict

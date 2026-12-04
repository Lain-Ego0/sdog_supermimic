# Copyright (c) 2026-2027 zh
"""内容：PROOF depth student：CNN 深度 latent、GRU 均值、方差头与滞回门控。"""

from __future__ import annotations

import torch
from torch import nn


class DepthEncoder(nn.Module):
    """两帧 44×23 深度 -> 64 维 CNN latent。"""

    def __init__(self, latent_dim: int = 64, history: int = 2):
        super().__init__()
        self.history = history
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(),
        )
        self.project = nn.Sequential(nn.Linear(64 * 3 * 6, 128), nn.ELU(), nn.Linear(128, latent_dim), nn.ELU())

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        batch, frames, height, width = depth.shape
        if frames != self.history or (height, width) != (23, 44):
            raise ValueError(f"Depth input must be [B,{self.history},23,44], got {tuple(depth.shape)}")
        return self.project(self.cnn(depth.reshape(batch * frames, 1, height, width))).reshape(batch, frames, -1)


def _mlp(input_dim: int, hidden, output_dim: int) -> nn.Sequential:
    layers, width = [], input_dim
    for size in hidden:
        layers.extend((nn.Linear(width, size), nn.ELU()))
        width = size
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


class DepthStudent(nn.Module):
    """教师本体编码器与 actor 冻结/微调，深度 CNN+GRU 估计教师高度 latent。"""

    def __init__(self, teacher, latent_dim: int = 64, history: int = 2):
        super().__init__()
        self.teacher = teacher
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)
        self.depth_encoder = DepthEncoder(latent_dim, history)
        self.rnn = nn.GRU(latent_dim * 2, latent_dim, batch_first=True)
        self.log_var_head = _mlp(latent_dim * 3, (64, 64), latent_dim)
        self.gate_head = _mlp(latent_dim * 4, (128, 128), 1)
        self.validity = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(), nn.Linear(32 * 6 * 11, 64), nn.ELU(), nn.Linear(64, 1),
        )
        self._gate_open = None
        self.train_actor = False

    def reset_gate(self, done: torch.Tensor | None = None):
        if done is None or self._gate_open is None:
            self._gate_open = None
            return
        self._gate_open[done] = False

    def unfreeze_actor(self):
        self.train_actor = True
        for parameter in self.teacher.actor.parameters():
            parameter.requires_grad_(True)

    def _gate(self, raw_gate: torch.Tensor, use_hysteresis: bool) -> torch.Tensor:
        if not use_hysteresis:
            return raw_gate
        if self._gate_open is None or self._gate_open.shape != raw_gate.shape:
            previous = torch.zeros_like(raw_gate, dtype=torch.bool)
        else:
            previous = self._gate_open
        opened = torch.where(previous, raw_gate >= 0.5, raw_gate >= 0.8)
        self._gate_open = opened.detach()
        return opened.to(raw_gate.dtype)

    def forward(self, history: torch.Tensor, depth: torch.Tensor, *, use_hysteresis: bool = False):
        normalized = self.teacher.normalizer(self.teacher.flatten_history(history))
        prop_latent = self.teacher.prop_encoder(normalized)
        current = normalized.index_select(-1, self.teacher.current_frame_indices)
        cnn_latent = self.depth_encoder(depth)
        sequence = torch.cat((prop_latent[:, None].expand(-1, cnn_latent.shape[1], -1), cnn_latent), -1)
        mu, _ = self.rnn(sequence)
        mu = mu[:, -1]
        cnn_feature = cnn_latent[:, -1]
        detached = torch.cat((mu.detach(), cnn_feature.detach(), prop_latent.detach()), -1)
        log_var = self.log_var_head(detached).clamp(-8.0, 5.0)
        gate_logit = self.gate_head(torch.cat(
            (prop_latent.detach(), log_var.detach(), mu.detach(), cnn_feature.detach()), -1))
        validity_logit = self.validity(depth[:, -1:].reshape(-1, 1, 23, 44))
        raw_gate = torch.sigmoid(gate_logit + validity_logit)
        gate = self._gate(raw_gate, use_hysteresis)
        action = self.teacher.actor(torch.cat((prop_latent, current, gate * mu), -1))
        return action, mu, log_var, raw_gate, gate

    def trainable_parameters(self):
        modules = [self.depth_encoder, self.rnn, self.log_var_head, self.gate_head, self.validity]
        if self.train_actor:
            modules.append(self.teacher.actor)
        return [parameter for module in modules for parameter in module.parameters()]


class ActionStudent(nn.Module):
    """动作级学生：深度卷积 latent 与教师本体 latent 直接回归教师动作，去掉高度 latent 瓶颈。"""

    def __init__(self, teacher, latent_dim: int = 64, history: int = 2):
        super().__init__()
        self.teacher = teacher
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)
        self.depth_encoder = DepthEncoder(latent_dim, history)
        self.head = _mlp(latent_dim + 45 + latent_dim, (256, 128), 12)

    def forward(self, history: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        normalized = self.teacher.normalizer(self.teacher.flatten_history(history))
        prop_latent = self.teacher.prop_encoder(normalized)
        current = normalized.index_select(-1, self.teacher.current_frame_indices)
        depth_latent = self.depth_encoder(depth)[:, -1]
        return self.head(torch.cat((prop_latent, current, depth_latent), -1))

    def trainable_parameters(self):
        return [parameter for module in (self.depth_encoder, self.head) for parameter in module.parameters()]

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers.mlp_layer import MLPLayer


class PreferenceFeatureExtractor(nn.Module):
    """Extract safety, comfort, efficiency, and social trajectory features."""
    def __init__(
        self,
        dt: float = 0.1,
        lambda_jerk: float = 0.1,
        d0: float = 2.0,
        hc: float = 0.8,
        wc: float = 1.5,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dt = dt
        self.lambda_jerk = lambda_jerk
        self.d0 = d0
        self.hc = hc
        self.wc = wc
        self.eps = eps

    @staticmethod
    def _safe_norm(x, dim=-1, eps=1e-6):
        return torch.sqrt(torch.clamp((x ** 2).sum(dim=dim), min=eps))

    def forward(self, loc, valid_mask=None, position=None, heading=None):
        """
        loc: [B, N, T, 2]
        """
        B, N, T, _ = loc.shape
        device = loc.device
        dtype = loc.dtype

        if valid_mask is None:
            valid_mask = torch.ones(B, N, T, dtype=torch.bool, device=device)
        elif valid_mask.dim() == 2:
            valid_mask = valid_mask.bool().unsqueeze(-1).expand(B, N, T)
        else:
            valid_mask = valid_mask.bool()
        loc = torch.nan_to_num(loc, nan=0.0, posinf=0.0, neginf=0.0)
        loc = loc.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        if position is None:
            position = torch.zeros(B, N, 2, device=device, dtype=dtype)
        else:
            position = torch.nan_to_num(position, nan=0.0, posinf=0.0, neginf=0.0)
        if heading is None:
            heading = torch.zeros(B, N, device=device, dtype=dtype)
        else:
            heading = torch.nan_to_num(heading, nan=0.0, posinf=0.0, neginf=0.0)
        scene_pos = position.unsqueeze(2) + loc

        vel = torch.diff(loc, dim=2, prepend=torch.zeros_like(loc[:, :, :1])) / self.dt
        acc = torch.diff(vel, dim=2) / self.dt
        acc_valid = valid_mask[:, :, 1:] & valid_mask[:, :, :-1]
        jerk = torch.diff(acc, dim=2) / self.dt
        jerk_valid = acc_valid[:, :, 1:] & acc_valid[:, :, :-1]

        def masked_mean(value, mask):
            mask = mask.to(dtype=value.dtype)
            return (value * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)

        vel_norm = self._safe_norm(vel, dim=-1, eps=self.eps)     # [B, N, T]

        f_comfort = -masked_mean(acc.square().sum(dim=-1), acc_valid)
        f_comfort = f_comfort - self.lambda_jerk * masked_mean(
            jerk.square().sum(dim=-1), jerk_valid
        )

        if N > 1:
            pos_i = scene_pos.unsqueeze(2)     # [B, N, 1, T, 2]
            pos_j = scene_pos.unsqueeze(1)     # [B, 1, N, T, 2]
            dp = pos_j - pos_i           # [B, N, N, T, 2]
            dist = self._safe_norm(dp, dim=-1, eps=self.eps)  # [B, N, N, T]

            vel_i = vel.unsqueeze(2)     # [B, N, 1, T, 2]
            vel_j = vel.unsqueeze(1)     # [B, 1, N, T, 2]
            dv = vel_i - vel_j           # [B, N, N, T, 2]

            agent_valid = valid_mask.any(dim=-1)
            pair_valid = agent_valid.unsqueeze(2) & agent_valid.unsqueeze(1)   # [B, N, N]
            eye = torch.eye(N, device=device, dtype=torch.bool).view(1, N, N)
            pair_valid = pair_valid & (~eye)

            n_ij = dp / (dist.unsqueeze(-1) + self.eps)
            closing = torch.clamp((dv * n_ij).sum(dim=-1), min=0.0)   # [B, N, N, T]
            safety_term = closing / dist.clamp_min(self.eps)
            pair_valid_time = (
                valid_mask.unsqueeze(2)
                & valid_mask.unsqueeze(1)
                & (~eye.unsqueeze(-1))
            )
            safety_term = safety_term.masked_fill(~pair_valid_time, 0.0)

            f_safety = -masked_mean(safety_term.max(dim=2).values, valid_mask)

            nbr_speed = vel_norm.unsqueeze(1).expand(B, N, N, T)  # neighbor as dim=2 after broadcast
            pair_valid_float = pair_valid_time.float()

            nbr_speed_sum = (nbr_speed * pair_valid_float).sum(dim=2)      # [B, N, T]
            nbr_count = pair_valid_float.sum(dim=2).clamp_min(1.0)         # [B, N, T]
            nbr_speed_mean = nbr_speed_sum / nbr_count

            f_efficiency = masked_mean(vel_norm - nbr_speed_mean, valid_mask)

            forward = torch.stack([heading.cos(), heading.sin()], dim=-1).unsqueeze(2)
            forward = forward.expand(B, N, T, 2)
            forward = torch.where(
                (vel.square().sum(dim=-1) > self.eps).unsqueeze(-1),
                vel / vel_norm.unsqueeze(-1).clamp_min(self.eps),
                forward,
            )
            lateral = torch.stack(
                [-forward[..., 1], forward[..., 0]], dim=-1
            )                                                              # [B, N, T, 2]

            heading_i = forward.unsqueeze(2)   # [B, N, 1, T, 2]
            lateral_i = lateral.unsqueeze(2)   # [B, N, 1, T, 2]

            delta_s = (dp * heading_i).sum(dim=-1)                         # [B, N, N, T]
            delta_l = (dp * lateral_i).sum(dim=-1)                         # [B, N, N, T]

            dyn_headway = self.d0 + self.hc * vel_norm                     # [B, N, T]
            dyn_headway = dyn_headway.unsqueeze(2)                         # [B, N, 1, T]

            social_term = torch.exp(
                -0.5 * (
                    (delta_s.pow(2) / (dyn_headway.pow(2) + self.eps))
                    + (delta_l.pow(2) / (self.wc ** 2 + self.eps))
                )
            )                                                              # [B, N, N, T]

            social_term = social_term.masked_fill(~pair_valid_time, 0.0)

            social_sum = social_term.sum(dim=2)                            # [B, N, T]
            social_cnt = pair_valid_time.float().sum(dim=2).clamp_min(1.0)
            f_social = -masked_mean(social_sum / social_cnt, valid_mask)

        else:
            f_safety = torch.zeros(B, N, device=device, dtype=dtype)
            f_efficiency = masked_mean(vel_norm, valid_mask)
            f_social = torch.zeros(B, N, device=device, dtype=dtype)

        feats = torch.stack(
            [f_safety, f_comfort, f_efficiency, f_social],
            dim=-1,
        )  # [B, N, 4]

        return feats


class AgentPredictor(nn.Module):
    def __init__(
        self,
        dim,
        future_steps,
        hidden_size=128,
        num_heads=4,
        dropout=0.1,
    ) -> None:
        super().__init__()

        self.future_steps = future_steps
        self.hidden_size = hidden_size
        self.input_proj = nn.Sequential(
            nn.Linear(dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
        )

        self.interaction_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ctx_norm = nn.LayerNorm(hidden_size)
        self.ctx_dropout = nn.Dropout(dropout)

        self.pref_dim = 4
        self.pref_net = nn.Sequential(
            nn.Linear(dim, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, self.pref_dim),
            nn.Softplus(),
        )

        self.pref_proj = nn.Sequential(
            nn.Linear(self.pref_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
        )

        self.pref_gate = nn.Sequential(
            nn.Linear(self.pref_dim, hidden_size),
            nn.Sigmoid(),
        )

        self.fusion_net = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
        )

        self.loc_predictor = MLPLayer(hidden_size, 2 * hidden_size, future_steps * 2)
        self.yaw_predictor = MLPLayer(hidden_size, 2 * hidden_size, future_steps * 2)
        self.vel_predictor = MLPLayer(hidden_size, 2 * hidden_size, future_steps * 2)

        self.feat_extractor = PreferenceFeatureExtractor(dt=0.1)

    def forward(
        self,
        target_x,
        global_x,
        valid_mask=None,
        agent_position=None,
        agent_heading=None,
        future_valid_mask=None,
    ):
        """
        Args:
            target_x: [B, N_target, D]
            global_x: [B, N_total, D]
        Returns:
            dict:
                prediction: [B, N_target, T, 6]
                aux_info: optional
        """
        if torch.isnan(target_x).any() or torch.isnan(global_x).any():
            raise ValueError("NaN detected in AgentPredictor input.")

        B, N, _ = target_x.shape

        target_emb = self.input_proj(target_x)   # [B, N, H]
        global_emb = self.input_proj(global_x)   # [B, N_total, H]

        safe_key_padding_mask = None
        if valid_mask is not None:
            safe_key_padding_mask = valid_mask.bool().clone()
            all_padded = safe_key_padding_mask.all(dim=1)
            if all_padded.any():
                safe_key_padding_mask[all_padded, 0] = False

        attn_output, _ = self.interaction_attn(
            query=target_emb,
            key=global_emb,
            value=global_emb,
            key_padding_mask=safe_key_padding_mask,
            need_weights=False,
        )
        target_ctx = self.ctx_norm(target_emb + self.ctx_dropout(attn_output))

        theta = self.pref_net(target_x)

        pref_feat = self.pref_proj(theta)                  # [B, N, H]
        pref_gate = self.pref_gate(theta)                  # [B, N, H]

        conditioned_ctx = target_ctx * (1.0 + pref_gate) + pref_feat
        fused_x = self.fusion_net(torch.cat([target_ctx, conditioned_ctx], dim=-1))

        loc = self.loc_predictor(fused_x).view(B, N, self.future_steps, 2)
        yaw = self.yaw_predictor(fused_x).view(B, N, self.future_steps, 2)
        vel = self.vel_predictor(fused_x).view(B, N, self.future_steps, 2)

        aux_info = {"theta": theta, "loc_init": loc}

        target_valid_mask = None
        if future_valid_mask is not None:
            target_valid_mask = future_valid_mask[:, :N].bool()
            if target_valid_mask.shape[-1] != self.future_steps:
                target_valid_mask = target_valid_mask[..., : self.future_steps]
                if target_valid_mask.shape[-1] < self.future_steps:
                    pad = self.future_steps - target_valid_mask.shape[-1]
                    target_valid_mask = F.pad(target_valid_mask, (0, pad), value=False)
        elif valid_mask is not None:
            target_valid_mask = ~valid_mask[:, 1:1 + N].unsqueeze(-1).expand(
                B, N, self.future_steps
            )
        else:
            target_valid_mask = torch.ones(
                B, N, dtype=torch.bool, device=target_x.device
            )

        pref_feats = self.feat_extractor(
            loc,
            valid_mask=target_valid_mask,
            position=agent_position,
            heading=agent_heading,
        )
        aux_info["pref_feats"] = pref_feats
        aux_info["reward"] = (theta * pref_feats).sum(dim=-1)

        prediction = torch.cat([loc, yaw, vel], dim=-1)

        return {
            "prediction": prediction,   # [B, N_target, T, 6]
            "aux_info": aux_info,
        }

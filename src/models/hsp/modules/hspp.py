import math
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer


class BernsteinValue(nn.Module):
    def __init__(self, degree: int = 4):
        super().__init__()
        self.degree = degree
        comb = []
        for k in range(degree + 1):
            c = math.factorial(degree) / (
                math.factorial(k) * math.factorial(degree - k)
            )
            comb.append(c)
        self.register_buffer("comb", torch.tensor(comb, dtype=torch.float32))

    def _basis(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [...], in [0, 1]
        return: [..., degree+1]
        """
        eps = 1e-6
        x = torch.clamp(x, eps, 1.0 - eps)
        basis = []
        for k in range(self.degree + 1):
            b = self.comb[k] * (x ** k) * ((1 - x) ** (self.degree - k))
            basis.append(b)
        return torch.stack(basis, dim=-1)

    def forward(self, u: torch.Tensor, control_points: torch.Tensor) -> torch.Tensor:
        """
        u: [B, R, M] or compatible
        control_points: [B, degree+1]
        return: [B, R, M]
        """
        basis = self._basis(u)  # [B, R, M, degree+1]
        cp = control_points[:, None, None, :]  # [B, 1, 1, degree+1]
        return (basis * cp).sum(dim=-1)

class HSPP_HyperNet(nn.Module):
    """
    1. SVO angle
    2. Bernstein control points
    """
    def __init__(self, dim: int, degree: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.degree = degree

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1 + degree + 1),
        )

    def forward(self, ego_context: torch.Tensor):
        """
        ego_context: [B, D]
        return:
            svo_angle: [B, 1]
            control_points: [B, degree+1]
        """
        out = self.net(ego_context)

        raw_phi = out[:, :1]
        raw_delta = out[:, 1:]

        # phi in [0, pi/2]
        svo_angle = torch.sigmoid(raw_phi) * (math.pi / 2.0)

        # strictly increasing control points via cumulative positive increments
        delta = F.softplus(raw_delta) + 1e-4
        control_points = torch.cumsum(delta, dim=-1)

        # normalize for numerical stability
        control_points = control_points / (control_points[:, -1:] + 1e-6)

        return svo_angle, control_points

class HSPPEvaluator(nn.Module):
    def __init__(self, dim: int, degree: int = 4):
        super().__init__()
        self.value_net = BernsteinValue(degree=degree)

        self.traj_encoder = nn.Sequential(
            nn.Linear(6, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
        )

        self.field_net = nn.Sequential(
            nn.Linear(dim + 4, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, 2),   # -> A_i, sigma_i
        )

    def _ego_utility(
        self,
        ego_traj: torch.Tensor,
        ref_line_info: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        ego_traj: [B, R, M, T, 6]
        return: [B, R, M] in [0, 1]
        """
        pos = ego_traj[..., :2]
        vel = ego_traj[..., 4:6]
        dt = 0.1

        if ref_line_info is None or "position" not in ref_line_info:
            speed = torch.norm(vel, dim=-1)
            acc = torch.diff(vel, dim=-2) / dt
            jerk = torch.diff(acc, dim=-2) / dt
            log_u = speed.mean(-1) - acc.square().sum((-2, -1)) - jerk.square().sum((-2, -1))
            return torch.exp((log_u - log_u.detach().amax(dim=(1, 2), keepdim=True)).clamp(-30.0, 0.0))

        ref_pos = ref_line_info["position"][..., :2].to(device=pos.device, dtype=pos.dtype)
        ref_vec = ref_line_info["vector"][..., :2].to(device=pos.device, dtype=pos.dtype)
        ref_valid = ref_line_info.get("valid_mask", None)
        if ref_valid is None:
            ref_valid = torch.ones(ref_pos.shape[:-1], dtype=torch.bool, device=pos.device)
        else:
            ref_valid = ref_valid.to(device=pos.device).bool()

        B, R, M, T, _ = pos.shape
        P = ref_pos.shape[-2]
        ref_ok = ref_valid.any(dim=-1)
        flat_pos = pos.reshape(B * R, M * T, 2)
        flat_ref = ref_pos.reshape(B * R, P, 2)
        flat_vec = ref_vec.reshape(B * R, P, 2)
        flat_valid = ref_valid.reshape(B * R, P)

        # Index selection is detached from the candidate trajectory so the
        # utility gradient remains well behaved.
        indices = []
        with torch.no_grad():
            for block in flat_pos.split(256, dim=1):
                d2 = (block.unsqueeze(2) - flat_ref.unsqueeze(1)).square().sum(-1)
                d2 = d2.masked_fill(~flat_valid.unsqueeze(1), float("inf"))
                indices.append(d2.argmin(dim=-1))
        idx = torch.cat(indices, dim=1)
        idx2 = idx.unsqueeze(-1).expand(-1, -1, 2)
        nearest = flat_ref.gather(1, idx2).reshape(B, R, M, T, 2)
        tangent = flat_vec.gather(1, idx2).reshape(B, R, M, T, 2)
        tangent = tangent / tangent.square().sum(-1, keepdim=True).clamp_min(1e-6).sqrt()
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)

        lateral = ((pos - nearest) * normal).sum(-1)
        progress = (vel * tangent).sum(-1)
        acc = torch.diff(vel, dim=-2) / dt
        jerk = torch.diff(acc, dim=-2) / dt
        log_u = (
            progress.mean(-1)
            - lateral.square().mean(-1)
            - acc.square().sum((-2, -1))
            - jerk.square().sum((-2, -1))
        )

        peak = log_u.masked_fill(~ref_ok.unsqueeze(-1), float("-inf")).amax((1, 2), keepdim=True)
        peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
        return torch.exp((log_u - peak).clamp(-30.0, 0.0)).masked_fill(
            ~ref_ok.unsqueeze(-1), 0.0
        )

    def _social_utility(
        self,
        ego_traj: torch.Tensor,
        neighbor_prediction: Optional[torch.Tensor],
        neighbor_valid_mask: Optional[torch.Tensor],
        neighbor_theta: Optional[torch.Tensor],
        neighbor_position: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        ego_traj: [B, R, M, T, 6]
        neighbor_prediction: [B, N, T, 6]
        neighbor_theta: [B, N, 4] or None
        return: [B, R, M] in [0, 1]
        """
        B, R, M, T, _ = ego_traj.shape
        device = ego_traj.device
        dtype = ego_traj.dtype

        if neighbor_prediction is None:
            return torch.ones(B, R, M, device=device, dtype=dtype)

        Tn = neighbor_prediction.shape[-2]
        T_eval = min(T, Tn)
        ego_traj = ego_traj[..., :T_eval, :]
        neighbor_prediction = neighbor_prediction[..., :T_eval, :]

        nbr_pos_raw = neighbor_prediction[..., :2]  # [B, N, T, 2]
        N = nbr_pos_raw.shape[1]
        if N == 0:
            return torch.ones(B, R, M, device=device, dtype=dtype)

        if neighbor_position is None:
            neighbor_position = torch.zeros(
                B, N, 2, device=device, dtype=nbr_pos_raw.dtype
            )
        else:
            neighbor_position = torch.nan_to_num(
                neighbor_position[..., :2], nan=0.0, posinf=0.0, neginf=0.0
            )
        nbr_pos_raw = nbr_pos_raw + neighbor_position[:, :, None, :]

        finite_mask = torch.isfinite(nbr_pos_raw).all(dim=-1).all(dim=-1)
        if neighbor_valid_mask is None:
            neighbor_valid_mask = finite_mask
        else:
            neighbor_valid_mask = neighbor_valid_mask.bool() & finite_mask

        valid_count = neighbor_valid_mask.sum(dim=1)  # [B]
        if valid_count.max() == 0:
            return torch.ones(B, R, M, device=device, dtype=dtype)

        # trajectory summary
        nbr_feat = self.traj_encoder(
            torch.nan_to_num(neighbor_prediction)
        ).mean(dim=-2)  # [B, N, D]

        if neighbor_theta is None:
            neighbor_theta = torch.zeros(B, N, 4, device=device, dtype=dtype)

        field_in = torch.cat([nbr_feat, neighbor_theta], dim=-1)
        field_param = self.field_net(field_in)  # [B, N, 2]

        A = torch.sigmoid(field_param[..., 0])  # [B, N], range: [0, 1]

        sigma = 2.0 + 6.0 * torch.sigmoid(field_param[..., 1])  # [B, N], range: [2, 8] m

        ego_pos = ego_traj[..., :2].unsqueeze(3)        # [B, R, M, 1, T, 2]
        nbr_pos = nbr_pos_raw.unsqueeze(1).unsqueeze(1) # [B, 1, 1, N, T, 2]

        dist2 = ((ego_pos - nbr_pos) ** 2).sum(dim=-1)  # [B, R, M, N, T]

        A = A[:, None, None, :, None]                   # [B, 1, 1, N, 1]
        sigma = sigma[:, None, None, :, None]           # [B, 1, 1, N, 1]

        field = A * torch.exp(-dist2 / (2.0 * sigma.pow(2)))  # [B, R, M, N, T]

        valid = neighbor_valid_mask[:, None, None, :, None]   # [B, 1, 1, N, 1]
        field = field.masked_fill(~valid, 0.0)

        social_cost = field.sum(dim=3).amax(dim=-1)
        u_social = torch.exp(-social_cost)

        return torch.clamp(u_social, 0.0, 1.0)

    def forward(
        self,
        ego_traj: torch.Tensor,
        svo_angle: torch.Tensor,
        control_points: torch.Tensor,
        neighbor_prediction: Optional[torch.Tensor] = None,
        neighbor_valid_mask: Optional[torch.Tensor] = None,
        neighbor_theta: Optional[torch.Tensor] = None,
        neighbor_position: Optional[torch.Tensor] = None,
        ref_line_info: Optional[Dict[str, torch.Tensor]] = None,
    ):
        """
        return:
            prospect_value: [B, R, M]
            base_utility: [B, R, M]
            ego_utility: [B, R, M]
            social_utility: [B, R, M]
        """
        u_ego = self._ego_utility(ego_traj, ref_line_info=ref_line_info)
        u_social = self._social_utility(
            ego_traj,
            neighbor_prediction=neighbor_prediction,
            neighbor_valid_mask=neighbor_valid_mask,
            neighbor_theta=neighbor_theta,
            neighbor_position=neighbor_position,
        )

        w_ego = torch.cos(svo_angle).view(-1, 1, 1)
        w_social = torch.sin(svo_angle).view(-1, 1, 1)

        base_utility = (w_ego * u_ego + w_social * u_social)
        base_utility = base_utility / (w_ego + w_social).clamp_min(1e-6)
        base_utility = torch.clamp(base_utility, 0.0, 1.0)

        prospect_value = self.value_net(base_utility, control_points)

        return prospect_value, base_utility, u_ego, u_social

class DecoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dropout) -> None:
        super().__init__()
        self.dim = dim

        self.r2r_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.m2m_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt,
        memory,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        m_pos: Optional[Tensor] = None,
    ):
        bs, R, M, D = tgt.shape

        tgt = tgt.transpose(1, 2).reshape(bs * M, R, D)
        tgt2 = self.norm1(tgt)
        r2r_padding = tgt_key_padding_mask.repeat_interleave(M, dim=0)
        r2r_empty = r2r_padding.all(dim=1)
        r2r_safe = r2r_padding.clone()
        if r2r_safe.shape[1] > 0 and r2r_empty.any():
            r2r_safe[r2r_empty, 0] = False
        tgt2 = self.r2r_attn(
            tgt2, tgt2, tgt2, key_padding_mask=r2r_safe
        )[0]
        tgt2 = tgt2.masked_fill(r2r_empty[:, None, None], 0.0)
        tgt = tgt + self.dropout1(tgt2)

        tgt_tmp = tgt.reshape(bs, M, R, D).transpose(1, 2).reshape(bs * R, M, D)
        tgt_valid_mask = ~tgt_key_padding_mask.reshape(-1)
        tgt_valid = tgt_tmp[tgt_valid_mask]
        tgt2_valid = self.norm2(tgt_valid)
        tgt2_valid, _ = self.m2m_attn(
            tgt2_valid + m_pos, tgt2_valid + m_pos, tgt2_valid
        )
        tgt_valid = tgt_valid + self.dropout2(tgt2_valid)

        tgt = torch.zeros_like(tgt_tmp)
        tgt[tgt_valid_mask] = tgt_valid

        tgt = tgt.reshape(bs, R, M, D).view(bs, R * M, D)
        tgt2 = self.norm3(tgt)
        tgt2 = self.cross_attn(
            tgt2, memory, memory, key_padding_mask=memory_key_padding_mask
        )[0]

        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm4(tgt)
        tgt2 = self.ffn(tgt2)
        tgt = tgt + self.dropout3(tgt2)
        tgt = tgt.reshape(bs, R, M, D)

        return tgt


class HierachicalDecoder(nn.Module):
    def __init__(
        self,
        num_mode,
        decoder_depth,
        dim,
        num_heads,
        mlp_ratio,
        dropout,
        future_steps,
        history_steps,
        yaw_constraint=False,
        cat_x=False,
        recursive_decoder: bool = False,
        residual_decoder: bool = False,
        independent_detokenizer: bool = False,
        wtd_with_history: bool = False,
        multihead_decoder: bool = False,
        hspp_degree: int = 4,
        hspp_score_weight: float = 0.3,
    ) -> None:
        super().__init__()

        self.num_mode = num_mode
        self.future_steps = future_steps
        self.history_steps = history_steps
        self.yaw_constraint = yaw_constraint
        self.cat_x = cat_x
        self.hspp_score_weight = hspp_score_weight

        self.decoder_blocks = nn.ModuleList(
            [
                DecoderLayer(dim, num_heads, mlp_ratio, dropout)
                for _ in range(decoder_depth)
            ]
        )

        self.r_pos_emb = FourierEmbedding(3, dim, 64)
        self.r_encoder = PointsEncoder(6, dim)

        self.q_proj = nn.Linear(2 * dim, dim)

        self.m_emb = nn.Parameter(torch.Tensor(1, 1, num_mode, dim))
        self.m_pos = nn.Parameter(torch.Tensor(1, num_mode, dim))

        if self.cat_x:
            self.cat_x_proj = nn.Linear(2 * dim, dim)

        self.loc_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.yaw_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.vel_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.pi_head = MLPLayer(dim, dim, 1)

        nn.init.normal_(self.m_emb, mean=0.0, std=0.01)
        nn.init.normal_(self.m_pos, mean=0.0, std=0.01)

        self.recursive_decoder = recursive_decoder
        self.residual_decoder = residual_decoder
        self.multihead_decoder = multihead_decoder
        self.wtd_with_history = wtd_with_history
        self.time_steps = (
            self.future_steps + self.history_steps
            if wtd_with_history else self.future_steps
        )
        self.independent_detokenizer = independent_detokenizer

        if recursive_decoder:
            if independent_detokenizer:
                self.detail_head = nn.ModuleList(
                    [MLPLayer(dim, 2 * dim, self.time_steps * 2)
                     for _ in range(decoder_depth + 1)]
                )
            else:
                self.detail_head = MLPLayer(dim, 2 * dim, self.time_steps * 2)

        if multihead_decoder:
            self.detail_head_0 = MLPLayer(dim, 2 * dim, self.time_steps * 2)
            self.detail_head_1 = MLPLayer(dim, 2 * dim, self.time_steps * 2)
            self.detail_head_2 = MLPLayer(dim, 2 * dim, self.time_steps * 2)
            self.detail_head_3 = MLPLayer(dim, 2 * dim, self.time_steps * 2)
            self.approximation_head = MLPLayer(dim, 2 * dim, self.time_steps * 2)
            self.detail_decoders = [
                self.detail_head_0,
                self.detail_head_1,
                self.detail_head_2,
                self.detail_head_3,
                self.approximation_head,
            ]

        if multihead_decoder and recursive_decoder:
            raise ValueError("multihead_decoder and recursive_decoder should not be both True")

        self.contextual_hspp = HSPP_HyperNet(dim=dim, degree=hspp_degree)
        self.hspp_evaluator = HSPPEvaluator(dim=dim, degree=hspp_degree)

    def forward(
        self,
        data,
        enc_data,
        neighbor_prediction: Optional[torch.Tensor] = None,
        neighbor_valid_mask: Optional[torch.Tensor] = None,
        neighbor_theta: Optional[torch.Tensor] = None,
        neighbor_position: Optional[torch.Tensor] = None,
    ):
        """
        neighbor_valid_mask: [B, N] bool
        neighbor_theta: [B, N, 4] optional
        """
        enc_emb = enc_data["enc_emb"]
        enc_key_padding_mask = enc_data["enc_key_padding_mask"]

        r_position = data["reference_line"]["position"]
        r_vector = data["reference_line"]["vector"]
        r_orientation = data["reference_line"]["orientation"]
        r_valid_mask = data["reference_line"]["valid_mask"]
        r_key_padding_mask = ~r_valid_mask.any(-1)

        r_feature = torch.cat(
            [
                r_position - r_position[..., 0:1, :2],
                r_vector,
                torch.stack([r_orientation.cos(), r_orientation.sin()], dim=-1),
            ],
            dim=-1,
        )

        bs, R, P, C = r_feature.shape
        r_valid_mask_flat = r_valid_mask.view(bs * R, P)
        r_feature_flat = r_feature.reshape(bs * R, P, C)
        r_emb = self.r_encoder(r_feature_flat, r_valid_mask_flat).view(bs, R, -1)

        r_pos = torch.cat([r_position[:, :, 0], r_orientation[:, :, 0, None]], dim=-1)
        r_emb = r_emb + self.r_pos_emb(r_pos)

        r_emb = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)
        m_emb = self.m_emb.repeat(bs, R, 1, 1)

        q = self.q_proj(torch.cat([r_emb, m_emb], dim=-1))

        residual = [q]
        for blk in self.decoder_blocks:
            d_q = blk(
                q,
                enc_emb,
                tgt_key_padding_mask=r_key_padding_mask,
                memory_key_padding_mask=enc_key_padding_mask,
                m_pos=self.m_pos,
            )
            if self.recursive_decoder and self.residual_decoder:
                residual.append(d_q.clone())
                q = q + d_q
            elif self.recursive_decoder and not self.residual_decoder:
                residual.append(d_q.clone())
                q = d_q
            else:
                q = d_q

            assert torch.isfinite(q).all()

        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            q = self.cat_x_proj(torch.cat([q, x], dim=-1))

        loc = self.loc_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        yaw = self.yaw_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        vel = self.vel_head(q).view(bs, R, self.num_mode, self.future_steps, 2)

        traj = torch.cat([loc, yaw, vel], dim=-1)

        pi_raw = self.pi_head(q).squeeze(-1)   # [B, R, M]

        ego_context = enc_emb[:, 0]            # [B, D]
        svo_angle, control_points = self.contextual_hspp(ego_context)

        hspp_info = {}
        prospect_value, base_utility, ego_utility, social_utility = self.hspp_evaluator(
            ego_traj=traj,
            svo_angle=svo_angle,
            control_points=control_points,
            neighbor_prediction=neighbor_prediction,
            neighbor_valid_mask=neighbor_valid_mask,
            neighbor_theta=neighbor_theta,
            neighbor_position=neighbor_position,
            ref_line_info=data.get("reference_line", None),
        )

        pi = pi_raw

        hspp_info["pi_raw"] = pi_raw
        hspp_info["prospect_value"] = prospect_value
        hspp_info["base_utility"] = base_utility
        hspp_info["ego_utility"] = ego_utility
        hspp_info["social_utility"] = social_utility
        hspp_info["svo_angle"] = svo_angle
        hspp_info["control_points"] = control_points

        details = []
        if self.recursive_decoder:
            for i, r in enumerate(residual):
                assert torch.isfinite(r).all()
                if self.independent_detokenizer:
                    detail = self.detail_head[i](r).view(
                        bs, R, self.num_mode, self.time_steps, 2
                    )
                    details.append(detail)
                else:
                    detail = self.detail_head(r).view(
                        bs, R, self.num_mode, self.time_steps, 2
                    )
                    details.append(detail)

        if self.multihead_decoder:
            for decoder in self.detail_decoders:
                detail = decoder(q).view(bs, R, self.num_mode, self.time_steps, 2)
                details.append(detail)

        return traj, pi, details, hspp_info

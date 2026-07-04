from __future__ import annotations

import torch
import torch.nn as nn

# ============================================================
# Channel-aware / Rician-aware FIS modules for Deep JSCC
#
# Controller logic:
#   Layer 1: latent-feature importance I(i,j)
#   Layer 2: spatial amplitude map A(i,j)
#
# Cleaned modes:
#   linear          : content-only linear spatial redistribution
#   importance_only : FIS content-only allocation, no local channel descriptor
#   channel_only    : local channel descriptor only, no content importance
#   full            : importance + instantaneous reliability gamma_eff_norm
#   full_k          : full + LoS/Rician K-factor descriptor
#
# The controller remains rule-based and has no trainable parameters.  All
# PSNR/SSIM differences therefore come from (i) the rule-based spatial map,
# (ii) the common power normalization, and (iii) any backbone fine-tuning
# performed under the selected controller mode.
# ============================================================


def _clamp01(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)


def _minmax_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if x.dim() == 4:
        b = x.shape[0]
        x_min = x.view(b, -1).min(dim=1)[0].view(b, 1, 1, 1)
        x_max = x.view(b, -1).max(dim=1)[0].view(b, 1, 1, 1)
        return (x - x_min) / (x_max - x_min + eps)
    if x.dim() == 3:
        b = x.shape[0]
        x_min = x.view(b, -1).min(dim=1)[0].view(b, 1, 1)
        x_max = x.view(b, -1).max(dim=1)[0].view(b, 1, 1)
        return (x - x_min) / (x_max - x_min + eps)
    raise ValueError(f"Expected 3D/4D tensor, got shape {tuple(x.shape)}")


def _mean_normalize(A: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize a spatial amplitude map so that mean(A)=1 per sample."""
    m = A.mean(dim=(1, 2), keepdim=True).clamp_min(eps)
    return A / m


def _safe_corr_batched(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean per-sample spatial correlation between two [B,H,W] tensors."""
    if a is None or b is None:
        return torch.tensor(0.0)
    if b.dim() == 4 and b.shape[1] == 1:
        b = b.squeeze(1)
    if a.dim() == 4 and a.shape[1] == 1:
        a = a.squeeze(1)
    if b.shape != a.shape:
        try:
            b = b[:, :1, :1].expand_as(a)
        except Exception:
            return torch.zeros((), device=a.device, dtype=a.dtype)
    af = a.reshape(a.shape[0], -1)
    bf = b.reshape(b.shape[0], -1)
    af = af - af.mean(dim=1, keepdim=True)
    bf = bf - bf.mean(dim=1, keepdim=True)
    den = af.norm(dim=1).clamp_min(eps) * bf.norm(dim=1).clamp_min(eps)
    return ((af * bf).sum(dim=1) / den).mean()


# ----------------------------
# Membership functions
# ----------------------------
def _mf_gauss(x: torch.Tensor, center: float, sigma: float) -> torch.Tensor:
    return torch.exp(-0.5 * ((x - center) / max(sigma, 1e-6)) ** 2)


def _mf_low(x: torch.Tensor, center: float = 0.18, sigma: float = 0.22) -> torch.Tensor:
    return _clamp01(_mf_gauss(x, center=center, sigma=sigma))


def _mf_med(x: torch.Tensor, center: float = 0.50, sigma: float = 0.20) -> torch.Tensor:
    return _clamp01(_mf_gauss(x, center=center, sigma=sigma))


def _mf_high(x: torch.Tensor, center: float = 0.82, sigma: float = 0.22) -> torch.Tensor:
    return _clamp01(_mf_gauss(x, center=center, sigma=sigma))


def _fuzzy_and(*args: torch.Tensor) -> torch.Tensor:
    out = args[0]
    for a in args[1:]:
        out = out * a
    return out


def _fuzzy_or(*args: torch.Tensor) -> torch.Tensor:
    out = args[0]
    for a in args[1:]:
        out = torch.maximum(out, a)
    return out


class FIS_Importance(nn.Module):
    """Layer-1 FIS: compute latent-feature importance I(i,j) in [0,1]."""

    def __init__(self, eps: float = 1e-8, rule_temp: float = 1.25, rule_floor: float = 0.01):
        super().__init__()
        self.eps = eps
        self.rule_temp = float(rule_temp)
        self.rule_floor = float(rule_floor)
        self.c = torch.tensor([0.88, 0.82, 0.68, 0.50, 0.18, 0.28, 0.62], dtype=torch.float32)

    @staticmethod
    def _edge_from_m(m: torch.Tensor) -> torch.Tensor:
        dx = torch.abs(m[:, :, 1:] - m[:, :, :-1])
        dy = torch.abs(m[:, 1:, :] - m[:, :-1, :])
        dx = torch.nn.functional.pad(dx, (0, 1, 0, 0))
        dy = torch.nn.functional.pad(dy, (0, 0, 0, 1))
        return 0.5 * (dx + dy)

    def _normalize_rules(self, rules: torch.Tensor) -> torch.Tensor:
        rules = (rules + self.rule_floor).pow(1.0 / self.rule_temp)
        den = rules.sum(dim=1, keepdim=True).clamp_min(self.eps)
        return rules / den

    def forward(self, z: torch.Tensor, return_rules: bool = False):
        m = z.abs().mean(dim=1)
        v = z.var(dim=1, unbiased=False)
        e = self._edge_from_m(m)

        m = _minmax_norm(m, self.eps)
        v = _minmax_norm(v, self.eps)
        e = _minmax_norm(e, self.eps)

        mL, mM, mH = _mf_low(m), _mf_med(m), _mf_high(m)
        vL, vM, vH = _mf_low(v), _mf_med(v), _mf_high(v)
        eL, eM, eH = _mf_low(e), _mf_med(e), _mf_high(e)

        r0 = _fuzzy_and(mH, vH)
        r1 = _fuzzy_and(mH, eH)
        r2 = _fuzzy_and(mM, _fuzzy_or(vH, eH))
        r3 = _fuzzy_and(mM, vM, eM)
        r4 = _fuzzy_and(mL, vL, eL)
        r5 = _fuzzy_and(mL, _fuzzy_or(vH, eH))
        r6 = _fuzzy_and(mH, vL, eL)

        rules_raw = torch.stack([r0, r1, r2, r3, r4, r5, r6], dim=1)
        rules = self._normalize_rules(rules_raw)

        c = self.c.to(z.device, z.dtype).view(1, -1, 1, 1)
        I = (rules * c).sum(dim=1).clamp(0.0, 1.0)

        if not return_rules:
            return I
        rule_id = torch.argmax(rules, dim=1)
        return I, rule_id, rules


class FIS_PowerAllocation(nn.Module):
    """
    Layer-2 FIS: compute the amplitude map A(i,j).

    Inputs:
      I(i,j)          : latent-feature importance.
      snr_db          : nominal SNR controlling global redistribution strength.
      channel_rel     : normalized instantaneous reliability gamma_eff_norm.
      los_rel         : normalized LoS/Rician descriptor K/(K+1), broadcast spatially.
      fading_selectivity: normalized spatial fluctuation of |h|^2.

    Rician-aware behavior:
      - Low reliability and low LoS dominance => stronger protection for important locations.
      - High LoS dominance and high reliability => damp redistribution to avoid Rician over-boost.
      - Mean normalization keeps the same average transmit amplitude/power comparison basis.
    """

    def __init__(
        self,
        a_min: float = 0.75,
        a_med: float = 1.00,
        a_high: float = 1.35,
        snr_min_db: float = 0.0,
        snr_max_db: float = 20.0,
        delta_min: float = 0.12,
        delta_max: float = 0.42,
        rule_temp: float = 1.20,
        rule_floor: float = 0.05,
        score_scale: float = 2.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.a_min = float(a_min)
        self.a_med = float(a_med)
        self.a_high = float(a_high)
        self.snr_min_db = float(snr_min_db)
        self.snr_max_db = float(snr_max_db)
        self.delta_min = float(delta_min)
        self.delta_max = float(delta_max)
        self.rule_temp = float(rule_temp)
        self.rule_floor = float(rule_floor)
        self.score_scale = float(score_scale)
        self.eps = eps

        # Base channel-aware consequents: [iHcL, iHcM, iHcH, iMcL, iM(cM/cH), iL]
        self.c_base = torch.tensor([+0.95, +0.60, +0.18, +0.35, +0.02, -0.35], dtype=torch.float32)

        # K-aware consequents: reduced boost for high-K/high-reliability positions.
        # [iHcLlL, iHcLlM, iHcLlH, iHcM, iHcHlH, iHcHnotLH, iMcL, iL]
        self.c_k = torch.tensor([+1.00, +0.74, +0.42, +0.42, +0.04, +0.16, +0.24, -0.32], dtype=torch.float32)
        self.last_extra = {}

    def _snr_unit(self, snr_db: float, device, dtype) -> torch.Tensor:
        s = (float(snr_db) - self.snr_min_db) / (self.snr_max_db - self.snr_min_db + self.eps)
        s = max(0.0, min(1.0, s))
        return torch.tensor(s, device=device, dtype=dtype)

    def _delta_from_snr(self, snr_u: float) -> float:
        """Low SNR gives stronger redistribution; high SNR gives softer redistribution."""
        return self.delta_min + (self.delta_max - self.delta_min) * (1.0 - float(snr_u))

    def _normalize_rules(self, rules: torch.Tensor) -> torch.Tensor:
        rules = (rules + self.rule_floor).pow(1.0 / self.rule_temp)
        den = rules.sum(dim=1, keepdim=True).clamp_min(self.eps)
        return rules / den

    def _prepare_spatial(self, value: torch.Tensor | None, I: torch.Tensor, fallback: float | torch.Tensor) -> torch.Tensor:
        """Return [B,H,W] descriptor in [0,1] aligned with I."""
        if value is None:
            if torch.is_tensor(fallback):
                x = fallback.to(device=I.device, dtype=I.dtype)
            else:
                x = torch.tensor(float(fallback), device=I.device, dtype=I.dtype)
            return _clamp01(x.view(1, 1, 1).expand_as(I))

        x = value if torch.is_tensor(value) else torch.tensor(value, device=I.device, dtype=I.dtype)
        x = x.to(device=I.device, dtype=I.dtype)

        if x.dim() == 0:
            x = x.view(1, 1, 1).expand_as(I)
        elif x.dim() == 1:
            x = x.view(-1, 1, 1).expand_as(I)
        elif x.dim() == 2 and x.shape[1] == 1:
            x = x.view(-1, 1, 1).expand_as(I)
        elif x.dim() == 4 and x.shape[1] == 1:
            x = x.squeeze(1)
        elif x.dim() == 4 and x.shape[1] != 1:
            x = x.mean(dim=1)

        if x.shape != I.shape:
            if x.dim() == 3 and x.shape[0] == I.shape[0]:
                x = x[:, :1, :1].expand_as(I)
            else:
                x = x.reshape(1, 1, 1).expand_as(I)
        return _clamp01(x)

    def forward(
        self,
        I: torch.Tensor,
        snr_db: float,
        budget: float = 1.0,
        channel_rel: torch.Tensor | None = None,
        los_rel: torch.Tensor | None = None,
        fading_selectivity: torch.Tensor | None = None,
        k_aware: bool = False,
        return_rules: bool = False,
    ):
        s = self._snr_unit(snr_db, device=I.device, dtype=I.dtype)
        C = self._prepare_spatial(channel_rel, I, fallback=s)
        L = self._prepare_spatial(los_rel, I, fallback=0.0)
        F = self._prepare_spatial(fading_selectivity, I, fallback=0.0)

        iL, iM, iH = _mf_low(I), _mf_med(I), _mf_high(I)
        cL, cM, cH = _mf_low(C), _mf_med(C), _mf_high(C)

        if k_aware:
            lL, lM, lH = _mf_low(L), _mf_med(L), _mf_high(L)
            not_lH = 1.0 - lH
            r0 = _fuzzy_and(iH, cL, lL)
            r1 = _fuzzy_and(iH, cL, lM)
            r2 = _fuzzy_and(iH, cL, lH)
            r3 = _fuzzy_and(iH, cM)
            r4 = _fuzzy_and(iH, cH, lH)
            r5 = _fuzzy_and(iH, cH, not_lH)
            r6 = _fuzzy_and(iM, cL)
            r7 = iL
            rules_raw = torch.stack([r0, r1, r2, r3, r4, r5, r6, r7], dim=1)
            cvec = self.c_k.to(I.device, I.dtype).view(1, -1, 1, 1)
        else:
            r0 = _fuzzy_and(iH, cL)
            r1 = _fuzzy_and(iH, cM)
            r2 = _fuzzy_and(iH, cH)
            r3 = _fuzzy_and(iM, cL)
            r4 = _fuzzy_and(iM, _fuzzy_or(cM, cH))
            r5 = iL
            rules_raw = torch.stack([r0, r1, r2, r3, r4, r5], dim=1)
            cvec = self.c_base.to(I.device, I.dtype).view(1, -1, 1, 1)

        rules = self._normalize_rules(rules_raw)
        score = (rules * cvec).sum(dim=1)
        score = score - score.mean(dim=(1, 2), keepdim=True)
        score = self.score_scale * score

        delta = self._delta_from_snr(float(s))
        delta_map = torch.full_like(I, float(delta))
        if k_aware:
            # High K means the channel is LoS-dominant and spatially less erratic; damp
            # aggressive redistribution.  Larger selectivity means local fades remain
            # relevant; preserve some extra protection there.
            los_damping = 1.0 - 0.30 * L
            selectivity_gain = 0.85 + 0.30 * F
            delta_map = delta_map * los_damping * selectivity_gain

        A_fis = torch.exp(delta_map * torch.tanh(score))
        A_fis = A_fis.clamp(min=self.a_min, max=self.a_high)

        A = float(budget) * A_fis + (1.0 - float(budget))
        A = _mean_normalize(A, eps=self.eps)

        self.last_extra = {
            "score_map": score.detach(),
            "delta_map": delta_map.detach(),
            "channel_rel": C.detach(),
            "los_rel": L.detach(),
            "fading_selectivity": F.detach(),
            "k_aware": torch.tensor(float(k_aware), device=I.device, dtype=I.dtype),
        }

        if not return_rules:
            return A
        rule_id = torch.argmax(rules, dim=1)
        return A, rule_id, rules


class FIS_SpatialPowerController(nn.Module):
    """Two-layer controller wrapper plus ablation modes."""

    MODE_ALIASES = {
        "rician_aware": "full_k",
        "full_rician": "full_k",
        "k_aware": "full_k",
        "full-k": "full_k",
        "channel": "channel_only",
    }

    def __init__(
        self,
        a_min: float = 0.75,
        a_med: float = 1.00,
        a_high: float = 1.35,
        alpha_linear: float = 1.10,
        snr_min_db: float = 0.0,
        snr_max_db: float = 20.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.imp = FIS_Importance(eps=eps)
        self.pow = FIS_PowerAllocation(
            a_min=a_min,
            a_med=a_med,
            a_high=a_high,
            snr_min_db=snr_min_db,
            snr_max_db=snr_max_db,
            eps=eps,
        )
        self.alpha_linear = float(alpha_linear)
        self.a_min = float(a_min)
        self.a_high = float(a_high)
        self.snr_min_db = float(snr_min_db)
        self.snr_max_db = float(snr_max_db)
        self.eps = eps

    @staticmethod
    def canonical_mode(mode: str) -> str:
        m = str(mode).lower().strip()
        return FIS_SpatialPowerController.MODE_ALIASES.get(m, m)

    @staticmethod
    def _rule_balance_loss(rule_strength: torch.Tensor, target: str = "uniform", eps: float = 1e-8) -> torch.Tensor:
        p = rule_strength.mean(dim=(0, 2, 3)).clamp_min(eps)
        p = p / p.sum()
        if target == "uniform":
            q = torch.full_like(p, 1.0 / p.numel())
            return torch.sum(p * torch.log(p / q))
        entropy = -(p * torch.log(p)).sum()
        return -entropy

    @staticmethod
    def _compute_control_metrics(
        A: torch.Tensor,
        I: torch.Tensor,
        channel_rel: torch.Tensor | None = None,
        los_rel: torch.Tensor | None = None,
        fading_selectivity: torch.Tensor | None = None,
        eps: float = 1e-8,
    ) -> dict:
        metrics = {
            "A_std": A.std(unbiased=False),
            "A_range": A.max() - A.min(),
            "I_A_corr": _safe_corr_batched(A, I, eps=eps).to(A.device),
        }
        if channel_rel is not None:
            metrics["A_channel_rel_corr"] = _safe_corr_batched(A, channel_rel, eps=eps).to(A.device)
            cr = channel_rel.squeeze(1) if channel_rel.dim() == 4 and channel_rel.shape[1] == 1 else channel_rel
            metrics["channel_rel_mean"] = cr.mean()
        if los_rel is not None:
            metrics["A_los_rel_corr"] = _safe_corr_batched(A, los_rel, eps=eps).to(A.device)
            lr = los_rel.squeeze(1) if los_rel.dim() == 4 and los_rel.shape[1] == 1 else los_rel
            metrics["los_rel_mean"] = lr.mean()
        if fading_selectivity is not None:
            fs = fading_selectivity.squeeze(1) if fading_selectivity.dim() == 4 and fading_selectivity.shape[1] == 1 else fading_selectivity
            metrics["fading_selectivity_mean"] = fs.mean()
        return metrics

    def forward(
        self,
        z: torch.Tensor,
        snr_db: float,
        budget: float,
        mode: str = "full",
        channel_rel: torch.Tensor | None = None,
        los_rel: torch.Tensor | None = None,
        fading_selectivity: torch.Tensor | None = None,
        return_info: bool = False,
    ):
        info = {}
        mode = self.canonical_mode(mode)

        if mode not in {"full", "full_k", "linear", "importance_only", "snr_only", "channel_only"}:
            raise ValueError(
                f"Unsupported FIS mode='{mode}'. Use linear, importance_only, channel_only, "
                "snr_only, full, or full_k."
            )

        if mode in {"snr_only", "channel_only"}:
            I = torch.full((z.shape[0], z.shape[2], z.shape[3]), 0.5, device=z.device, dtype=z.dtype)
            if return_info:
                info["I"] = I
        else:
            if return_info:
                I, rid1, rs1 = self.imp(z, return_rules=True)
                info.update({
                    "I": I,
                    "rule1_id": rid1,
                    "rule1_strength": rs1,
                    "rule1_balance_loss": self._rule_balance_loss(rs1, eps=self.eps),
                })
            else:
                I = self.imp(z, return_rules=False)

        # Cleaned ablations:
        # - snr_only uses nominal SNR only, hence no spatial channel descriptor.
        # - importance_only also removes local channel descriptors.
        # - channel_only keeps local channel descriptors but removes content importance.
        snr_use = 10.0 if mode == "importance_only" else float(snr_db)
        use_local_channel = mode in {"full", "full_k", "channel_only"}
        channel_rel_use = channel_rel if use_local_channel else None
        los_rel_use = los_rel if mode == "full_k" else None
        fading_selectivity_use = fading_selectivity if mode == "full_k" else None

        if mode == "linear":
            I_c = I - I.mean(dim=(1, 2), keepdim=True)
            s = self.pow._snr_unit(snr_use, device=I.device, dtype=I.dtype)
            amp = self.pow._delta_from_snr(float(s))
            score = self.alpha_linear * I_c
            A_fis = torch.exp(amp * torch.tanh(score))
            A_fis = A_fis.clamp(min=self.a_min, max=self.a_high)
            A = float(budget) * A_fis + (1.0 - float(budget))
            A = _mean_normalize(A, eps=self.eps)
            if not return_info:
                return A
            info["A_raw"] = score
            info["A"] = A
            info["score_map"] = score.detach()
            info["delta_map"] = torch.full_like(I, float(amp)).detach()
            info.update(self._compute_control_metrics(A, I, eps=self.eps))
            return A, info

        if return_info:
            A, rid2, rs2 = self.pow(
                I,
                snr_use,
                budget=budget,
                channel_rel=channel_rel_use,
                los_rel=los_rel_use,
                fading_selectivity=fading_selectivity_use,
                k_aware=(mode == "full_k"),
                return_rules=True,
            )
            extra = getattr(self.pow, "last_extra", {})
            info.update({
                "A": A,
                "rule2_id": rid2,
                "rule2_strength": rs2,
                "rule2_balance_loss": self._rule_balance_loss(rs2, eps=self.eps),
            })
            for k in ["score_map", "delta_map", "channel_rel", "los_rel", "fading_selectivity", "k_aware"]:
                if k in extra:
                    info[k] = extra[k]
            info.update(self._compute_control_metrics(
                A,
                I,
                channel_rel=channel_rel_use,
                los_rel=los_rel_use,
                fading_selectivity=fading_selectivity_use,
                eps=self.eps,
            ))
            return A, info

        A = self.pow(
            I,
            snr_use,
            budget=budget,
            channel_rel=channel_rel_use,
            los_rel=los_rel_use,
            fading_selectivity=fading_selectivity_use,
            k_aware=(mode == "full_k"),
            return_rules=False,
        )
        return A

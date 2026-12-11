from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ABMs.Chiarella.ChiarellaMarketModel import CLASS_NAMES, CLASS_TO_ID, ID_TO_CLASS
from Chiarella.utilities.data_reader import FEATURE_COLUMNS

N_FEATURES = len(FEATURE_COLUMNS)
N_ACTIONS = 3


class _Policy(nn.Module):
    """Common interface: forward() samples a one-hot action with straight-through Gumbel-Softmax."""

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gumbel_softmax(self.forward_logits(x), tau=1.0, hard=True, dim=-1)

    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


class _NormalizedPolicy(_Policy):
    """Policy with a fixed input standardization fitted via set_normalization()."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean.detach().to(self.feat_mean.device, self.feat_mean.dtype))
        self.feat_std.copy_(std.detach().clamp(min=1e-6).to(self.feat_std.device, self.feat_std.dtype))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.feat_mean) / self.feat_std


class ScoreThresholdAgentPolicy(_NormalizedPolicy):
    """
    Score-based policy for one agent class (used by the fundamentalist).

    Architecture:
        Linear(input_dim, hidden_dim) → Tanh
        Linear(hidden_dim, 1)         → scalar score
        learnable thresholds          → p(sell, hold, buy)
    """

    def __init__(
        self,
        input_dim: int = N_FEATURES,
        hidden_dim: int = 32,
        n_actions: int = N_ACTIONS,
        init_buy_threshold: float = 0.03,
        init_sell_threshold: float = -0.03,
        temperature: float = 40.0,
    ):
        super().__init__(input_dim)
        self.score_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        center = 0.5 * (init_buy_threshold + init_sell_threshold)
        gap = max(init_buy_threshold - init_sell_threshold, 1e-3)
        self.theta_center = nn.Parameter(torch.tensor(center, dtype=torch.float32))
        self.log_gap = nn.Parameter(torch.log(torch.expm1(torch.tensor(gap, dtype=torch.float32))))
        self.temperature = float(temperature)

    def _thresholds(self) -> tuple[torch.Tensor, torch.Tensor]:
        gap = F.softplus(self.log_gap).clamp(min=1e-4)
        theta_sell = self.theta_center - 0.5 * gap
        theta_buy = self.theta_center + 0.5 * gap
        return theta_sell, theta_buy

    def compute_score(self, x: torch.Tensor) -> torch.Tensor:
        """Return [N] latent scalar score."""
        return self.score_net(self._normalize(x)).squeeze(-1)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return [N, n_actions] log-probabilities."""
        return torch.log(self.forward_probs(x).clamp(min=1e-8))

    def forward_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Return [N, n_actions] action probabilities."""
        score = self.compute_score(x)
        theta_sell, theta_buy = self._thresholds()

        p_buy = torch.sigmoid(self.temperature * (score - theta_buy))
        p_sell = torch.sigmoid(self.temperature * (theta_sell - score))
        p_hold = (1.0 - p_buy - p_sell).clamp(min=1e-8)
        probs = torch.stack([p_sell, p_hold, p_buy], dim=-1)
        return probs / probs.sum(dim=-1, keepdim=True)

    def get_params(self) -> dict:
        theta_sell, theta_buy = self._thresholds()
        return {
            "theta_buy": float(theta_buy.detach().cpu().item()),
            "theta_sell": float(theta_sell.detach().cpu().item()),
            "temperature": float(self.temperature),
        }


class MLPAgentPolicy(_NormalizedPolicy):
    """
    Plain 3-way classifier for one agent class (used by the chartist).

    Architecture:
        Linear(input_dim, hidden_dim) → Tanh
        Linear(hidden_dim, n_actions) → softmax → p(sell, hold, buy)
    """

    def __init__(
        self,
        input_dim: int = N_FEATURES,
        hidden_dim: int = 32,
        n_actions: int = N_ACTIONS,
    ):
        super().__init__(input_dim)
        self.action_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return [N, n_actions] log-probabilities."""
        return F.log_softmax(self.action_net(self._normalize(x)), dim=-1)

    def forward_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Return [N, n_actions] action probabilities."""
        return self.forward_logits(x).exp()

    def get_params(self) -> dict:
        return {}


class NoisePolicy(_Policy):
    """Constant categorical policy for noise traders."""

    def __init__(self, n_actions: int = N_ACTIONS):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_actions, dtype=torch.float32))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits.unsqueeze(0).expand(x.shape[0], -1)

    def forward_probs(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_logits(x), dim=-1)

    def get_params(self) -> dict:
        probs = F.softmax(self.logits.detach().cpu(), dim=-1)
        return {
            "p_sell": float(probs[0].item()),
            "p_hold": float(probs[1].item()),
            "p_buy": float(probs[2].item()),
        }

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.logits)


CHARTIST_FEATURE_SETS = {
    "all": list(FEATURE_COLUMNS),
    "stationary": [
        "return", "trend", "volatility", "log_mispricing", "prev_agg_demand",
        *[c for c in FEATURE_COLUMNS if c.startswith("return_lag_")],
    ],
    "trend": ["trend"],
}


def set_chartist_features(mode: str) -> None:
    """Select the chartist inputs for every MarketMLPEnsemble built afterwards.

    "all" (default) feeds every feature; "stationary" drops the level-type
    features (prices, cash, wealth, inventory) that drift over a run;
    "trend" feeds only the trend, the same signal the ABM chartist rule uses.
    """
    cols = CHARTIST_FEATURE_SETS[mode]
    MarketMLPEnsemble.FEATURE_NAMES["chartist"] = list(cols)
    MarketMLPEnsemble.FEATURE_INDICES["chartist"] = [FEATURE_COLUMNS.index(c) for c in cols]


class MarketMLPEnsemble(nn.Module):
    """
    One policy per agent class, routed by class_id (CLASS_TO_ID: 0
    fundamentalist, 1 chartist, 2 noise).

    Interface
    ---------
    forward_logits(x, class_id) → [N, 3] log-probabilities
    forward_probs(x, class_id)  → [N, 3] probabilities
    forward(x, class_id)        → [N, 3] sampled one-hot actions
    get_learner(class_id)       → the policy module for that class
    """

    FEATURE_NAMES = {
        "fundamentalist": list(FEATURE_COLUMNS),
        "chartist": list(FEATURE_COLUMNS),
        "noise": ["bias"],
    }
    FEATURE_INDICES = {
        "fundamentalist": list(range(N_FEATURES)),
        "chartist": list(range(N_FEATURES)),
        "noise": [],
    }

    def __init__(
        self,
        input_dim: int = N_FEATURES,
        hidden_dim: int = 32,
        n_actions: int = N_ACTIONS,
        fund_fixed: bool = False,
        freeze_non_chartist: bool = False,
    ):
        """
        fund_fixed : the fundamentalist is a frozen NoisePolicy (a constant,
            feature-blind action distribution) instead of a learned rule.
        freeze_non_chartist : freeze the fundamentalist and noise policies
            (requires_grad=False), so only the chartist is trained.
        """
        super().__init__()
        compact_hidden_dim = max(8, hidden_dim // 2)
        self.input_dim = input_dim
        self.fund_fixed = fund_fixed
        self.class_input_dims = {
            name: max(len(self.FEATURE_INDICES[name]), 1) for name in CLASS_NAMES
        }
        self.fundamentalist_mlp = (
            NoisePolicy(n_actions)
            if fund_fixed
            else ScoreThresholdAgentPolicy(
                self.class_input_dims["fundamentalist"],
                compact_hidden_dim,
                n_actions,
                init_buy_threshold=0.08,
                init_sell_threshold=-0.08,
            )
        )
        self.chartist_mlp = MLPAgentPolicy(
            self.class_input_dims["chartist"],
            compact_hidden_dim,
            n_actions,
        )
        self.noise_mlp = NoisePolicy(n_actions)
        self.learners = nn.ModuleList([
            self.fundamentalist_mlp,
            self.chartist_mlp,
            self.noise_mlp,
        ])
        self.freeze_non_chartist = freeze_non_chartist
        if fund_fixed or freeze_non_chartist:
            for p in self.fundamentalist_mlp.parameters():
                p.requires_grad_(False)
        if freeze_non_chartist:
            for p in self.noise_mlp.parameters():
                p.requires_grad_(False)

    def get_learner(self, class_id: int) -> nn.Module:
        return self.learners[class_id]

    def select_class_features(self, x: torch.Tensor, class_id: int | str) -> torch.Tensor:
        class_name = class_id if isinstance(class_id, str) else ID_TO_CLASS[int(class_id)]
        return self._select_class_features(x, class_name)

    def _select_class_features(self, x: torch.Tensor, class_name: str) -> torch.Tensor:
        idx = self.FEATURE_INDICES[class_name]
        if not idx:
            return torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)
        return x[:, idx]

    def _route(self, x: torch.Tensor, class_id: torch.Tensor, method: str) -> torch.Tensor:
        out = torch.zeros(x.shape[0], N_ACTIONS, device=x.device, dtype=x.dtype)
        for cid, mlp in enumerate(self.learners):
            mask = class_id == cid
            if mask.any():
                x_sel = self._select_class_features(x[mask], ID_TO_CLASS[cid])
                out[mask] = getattr(mlp, method)(x_sel)
        return out

    def forward_logits(self, x: torch.Tensor, class_id: torch.Tensor) -> torch.Tensor:
        """Return [N, 3] log-probabilities routed per class."""
        return self._route(x, class_id, "forward_logits")

    def forward_probs(self, x: torch.Tensor, class_id: torch.Tensor) -> torch.Tensor:
        """Return [N, 3] action probabilities routed per class."""
        return self._route(x, class_id, "forward_probs")

    def forward(self, x: torch.Tensor, class_id: torch.Tensor) -> torch.Tensor:
        """Sample one-hot actions for each trader according to its class policy."""
        return self._route(x, class_id, "forward")

    def get_all_params(self) -> dict[str, dict]:
        return {
            name: self.get_learner(CLASS_TO_ID[name]).get_params()
            for name in CLASS_NAMES
        }

    def reset_parameters(self) -> None:
        for mlp in self.learners:
            mlp.reset_parameters()

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ABMs.Chiarella.ChiarellaMarketModel import CLASS_NAMES, CLASS_TO_ID, per_class, trader_classes
from Chiarella.models.mlp import MarketMLPEnsemble, N_FEATURES


@dataclass
class SoftMarketState:
    """
    Continuous market state. Scalars: log_price, log_fundamental,
    prev_log_price, prev_agg_demand. Per trader [N]: inventory, cash,
    prev_action (0 = sell, 1 = hold, 2 = buy, soft in [0, 2]).
    return_window: recent log returns.
    """

    log_price: torch.Tensor
    log_fundamental: torch.Tensor
    inventory: torch.Tensor
    cash: torch.Tensor
    prev_log_price: torch.Tensor
    return_window: torch.Tensor
    prev_agg_demand: torch.Tensor
    prev_action: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.log_price.device

    def detach(self) -> "SoftMarketState":
        """Detach all tensors (use between rollout chunks to save memory)."""
        return SoftMarketState(
            log_price=self.log_price.detach(),
            log_fundamental=self.log_fundamental.detach(),
            inventory=self.inventory.detach(),
            cash=self.cash.detach(),
            prev_log_price=self.prev_log_price.detach(),
            return_window=self.return_window.detach(),
            prev_agg_demand=self.prev_agg_demand.detach(),
            prev_action=self.prev_action.detach(),
        )


class DifferentiableChiarellaMarket(nn.Module):
    """
    Differentiable surrogate of the Chiarella market ABM.

    Parameters
    ----------
    rule_ensemble : MarketMLPEnsemble
        Soft action probabilities via forward_probs(x, class_id).
    class_id : Tensor[N, long]
        Fixed trader class labels.
    n_traders : int
    q_max : float | Tensor[N]
        Maximum continuous order size (the ABM trade size), scalar or per trader.
    impact_strength : float
        Price impact parameter.
    max_inventory : float
        Used only to normalise the inventory feature.
    initial_cash : float | Tensor[N]
        Used to normalise the cash feature; scalar or per trader.
    trend_window : int
        Return window for trend signal.
    vol_window : int
        Return window for volatility signal.
    integer_shares : bool
        If True, buys are capped by floor(cash / price) as in the ABM, which
        trades whole shares; otherwise by the continuous cash / price.
    """

    def __init__(
        self,
        rule_ensemble: MarketMLPEnsemble,
        class_id: torch.Tensor,
        n_traders: int,
        q_max: float | torch.Tensor = 1.0,
        impact_strength: float = 0.01,
        max_inventory: float = 20.0,
        initial_cash: float | torch.Tensor = 1000.0,
        trend_window: int = 5,
        vol_window: int = 10,
        integer_shares: bool = False,
    ):
        super().__init__()
        self.rule_ensemble = rule_ensemble
        self.register_buffer("class_id", class_id.long())
        self.n_traders = n_traders
        q_max_t = q_max if torch.is_tensor(q_max) else torch.full((n_traders,), float(q_max))
        cash_t = initial_cash if torch.is_tensor(initial_cash) else torch.full((n_traders,), float(initial_cash))
        self.register_buffer("q_max", q_max_t.float())
        self.impact = impact_strength
        self.max_inventory = max_inventory
        self.register_buffer("initial_cash", cash_t.float())
        self.trend_window = trend_window
        self.vol_window = vol_window
        self._rw_len = max(trend_window, vol_window)
        self.integer_shares = integer_shares

    def _build_features(self, state: SoftMarketState) -> torch.Tensor:
        """[N, F] feature matrix, columns in data_reader.FEATURE_COLUMNS order."""
        dev = state.device
        N = state.inventory.shape[0]

        price = state.log_price.exp()
        prev_price = state.prev_log_price.exp()
        ret = (state.log_price - state.prev_log_price).expand(N)
        fundamental = state.log_fundamental.exp()

        rw = state.return_window
        trend_rw = rw[-self.trend_window:] if self.trend_window > 0 else torch.zeros(0, device=dev)
        vol_rw = rw[-self.vol_window:] if self.vol_window > 0 else torch.zeros(0, device=dev)
        trend = trend_rw.mean() if trend_rw.numel() > 0 else torch.zeros((), device=dev)
        volatility = (
            vol_rw.std(correction=0) if vol_rw.numel() > 1 else torch.zeros((), device=dev)
        )

        prior_log_prices = [state.log_price, state.prev_log_price]
        cursor = state.prev_log_price
        if rw.numel() > 1:
            for prev_ret in reversed(rw[:-1]):
                cursor = cursor - prev_ret
                prior_log_prices.append(cursor)
                if len(prior_log_prices) >= 6:
                    break
        while len(prior_log_prices) < 6:
            prior_log_prices.append(prior_log_prices[-1])
        price_lags = [prior_log_prices[lag].exp().expand(N) for lag in range(2, 6)]

        prior_returns = [val.expand(N) for val in reversed(rw[:-1][-4:])]
        while len(prior_returns) < 4:
            prior_returns.append(torch.zeros(N, device=dev, dtype=price.dtype))

        mispricing = fundamental - price
        log_mispricing = state.log_fundamental - state.log_price

        wealth = state.cash + state.inventory * price
        mean_wealth = wealth.mean().clamp(min=1e-6)

        x = torch.stack(
            [
                price.expand(N),
                prev_price.expand(N),
                ret,
                trend.expand(N),
                volatility.expand(N),
                fundamental.expand(N),
                mispricing.expand(N),
                log_mispricing.expand(N),
                state.prev_agg_demand.expand(N),
                state.inventory,
                state.cash,
                wealth,
                state.inventory / self.max_inventory,
                state.cash / self.initial_cash,
                wealth / mean_wealth,
                state.prev_action,
                *price_lags,
                *prior_returns,
            ],
            dim=-1,
        )
        return x

    def step(
        self,
        state: SoftMarketState,
        log_fundamental: Optional[torch.Tensor] = None,
        hard: bool = False,
    ) -> tuple[SoftMarketState, dict]:
        """
        One fully differentiable market step.

        Parameters
        ----------
        state : SoftMarketState
            State entering this step (end of the previous step).
        log_fundamental : optional scalar Tensor
            Fundamental for this step (exogenous data). As in the ABM, it is
            updated before traders decide. If None, it is held constant.
        hard : bool
            If True, sample one-hot actions instead of using soft probabilities
            (inference only).

        Returns
        -------
        next_state : SoftMarketState
        aux : dict of intermediate tensors (features, probabilities, demand, ...)
        """
        if log_fundamental is not None:
            state = replace(state, log_fundamental=log_fundamental)

        x = self._build_features(state)

        if hard:
            probs = self.rule_ensemble.forward(x, self.class_id)
        else:
            probs = self.rule_ensemble.forward_probs(x, self.class_id)
        p_sell = probs[:, 0]
        p_hold = probs[:, 1]
        p_buy = probs[:, 2]

        price = state.log_price.exp()
        affordable = state.cash / (price + 1e-6)
        if self.integer_shares:
            affordable = torch.floor(affordable + 1e-6)
        buy_cap = affordable.clamp(min=0.0).clamp(max=self.q_max)
        sell_cap = state.inventory.clamp(min=0.0).clamp(max=self.q_max)
        q_buy = p_buy * buy_cap
        q_sell = p_sell * sell_cap
        q_net = q_buy - q_sell
        agg_demand = q_net.sum()

        log_p_next = state.log_price + self.impact * agg_demand / self.n_traders
        ret = log_p_next - state.log_price

        inventory_next = state.inventory + q_buy - q_sell
        cash_next = state.cash - q_buy * price + q_sell * price
        price_next = log_p_next.exp()
        wealth_next = cash_next + inventory_next * price_next

        rw_next = torch.cat([state.return_window, ret.unsqueeze(0)], dim=0)
        if rw_next.numel() > self._rw_len:
            rw_next = rw_next[-self._rw_len:]

        prev_action_next = p_hold + 2.0 * p_buy

        next_state = SoftMarketState(
            log_price=log_p_next,
            log_fundamental=state.log_fundamental,
            inventory=inventory_next,
            cash=cash_next,
            prev_log_price=state.log_price,
            return_window=rw_next,
            prev_agg_demand=agg_demand,
            prev_action=prev_action_next,
        )

        aux = {
            "x": x,
            "probs": probs,
            "p_sell": p_sell,
            "p_buy": p_buy,
            "agg_demand": agg_demand,
            "total_volume": (q_buy + q_sell).sum(),
            "class_demand": torch.stack(
                [q_net[self.class_id == cid].sum() for cid in range(3)]
            ),
            "log_p_next": log_p_next,
            "ret": ret,
            "wealth_next": wealth_next,
            "log_fundamental": state.log_fundamental,
            "class_inventory_next": torch.stack(
                [inventory_next[self.class_id == cid].mean() for cid in range(3)]
            ),
            "class_wealth_next": torch.stack(
                [wealth_next[self.class_id == cid].mean() for cid in range(3)]
            ),
        }
        return next_state, aux

    def simulate(
        self,
        initial_state: SoftMarketState,
        steps: int,
        log_fundamentals: Optional[torch.Tensor] = None,
        hard: bool = False,
    ) -> tuple[list[SoftMarketState], list[dict]]:
        """
        Roll out the differentiable simulator for `steps` steps.

        Parameters
        ----------
        initial_state : SoftMarketState
        steps : int
        log_fundamentals : Tensor[steps] or None
            Exogenous log-fundamental sequence. If None, held constant.
        hard : bool

        Returns
        -------
        states : list of SoftMarketState, length steps+1
        auxs   : list of aux dicts, length steps
        """
        states = [initial_state]
        auxs: list[dict] = []
        state = initial_state
        for t in range(steps):
            lf = log_fundamentals[t] if log_fundamentals is not None else None
            state, aux = self.step(state, log_fundamental=lf, hard=hard)
            states.append(state)
            auxs.append(aux)
        return states, auxs

    def forward(self, state: SoftMarketState) -> tuple[SoftMarketState, dict]:
        return self.step(state)


def demand_sign_loss(aux: dict) -> torch.Tensor:
    """Penalise mean buy + sell probability below 0.05, so the model does not collapse to all-hold."""
    active = (aux["p_buy"] + aux["p_sell"]).mean()
    return torch.relu(0.05 - active)


# Macro panel series (beyond price and traded volume, which have their own loss terms)
# that the diff sim can be trained to match; names are the ABM macro CSV columns.
MACRO_LOSS_COLUMNS = [
    "return",
    "volatility",
    "mispricing",
    "aggregate_signed_demand",
    *[f"{prefix}_{cls}" for prefix in ("demand", "avg_inventory", "avg_wealth") for cls in CLASS_NAMES],
]


def macro_series(aux: dict) -> dict:
    """The MACRO_LOSS_COLUMNS of one step, read off its aux dict as the macro CSV defines them."""
    out = {
        "return": aux["ret"],
        "volatility": aux["x"][0, 4],
        "mispricing": aux["log_fundamental"].exp() - aux["log_p_next"].exp(),
        "aggregate_signed_demand": aux["agg_demand"],
    }
    for cid, cls in enumerate(CLASS_NAMES):
        out[f"demand_{cls}"] = aux["class_demand"][cid]
        out[f"avg_inventory_{cls}"] = aux["class_inventory_next"][cid]
        out[f"avg_wealth_{cls}"] = aux["class_wealth_next"][cid]
    return out


def rollout_market_loss(
    auxs: list[dict],
    target_log_prices: torch.Tensor,
    lambda_price: float = 1.0,
    lambda_activity: float = 0.05,
    target_volumes: torch.Tensor | None = None,
    lambda_volume: float = 0.0,
    target_macro: dict | None = None,
    macro_scales: dict | None = None,
    lambda_macro: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """
    Mean over steps of lambda_price * MSE(log price) + lambda_activity * demand_sign_loss
    + lambda_volume * MSE(log(1 + traded volume)) (the last only with target_volumes)
    + lambda_macro * mean over the target_macro columns of ((pred - true) / std)^2
    (only with target_macro and macro_scales; see MACRO_LOSS_COLUMNS).
    """
    T = max(len(auxs), 1)
    total = torch.zeros((), device=target_log_prices.device)
    logs = {"loss_price": 0.0, "loss_activity": 0.0, "loss_volume": 0.0, "loss_macro": 0.0, "loss_total": 0.0}
    use_volume = lambda_volume > 0.0 and target_volumes is not None
    use_macro = lambda_macro > 0.0 and bool(target_macro) and macro_scales is not None
    for i, (aux, target) in enumerate(zip(auxs, target_log_prices)):
        lp = F.mse_loss(aux["log_p_next"], target)
        la = demand_sign_loss(aux)
        step_loss = lambda_price * lp + lambda_activity * la
        if use_volume:
            lv = (torch.log1p(aux["total_volume"]) - torch.log1p(target_volumes[i])) ** 2
            step_loss = step_loss + lambda_volume * lv
            logs["loss_volume"] += float(lv.item())
        if use_macro:
            pred = macro_series(aux)
            lm = torch.stack([((pred[c] - y[i]) / macro_scales[c]) ** 2 for c, y in target_macro.items()]).mean()
            step_loss = step_loss + lambda_macro * lm
            logs["loss_macro"] += float(lm.item())
        total = total + step_loss
        logs["loss_price"] += float(lp.item())
        logs["loss_activity"] += float(la.item())
        logs["loss_total"] += float(step_loss.item())
    return total / T, {k: v / T for k, v in logs.items()}


def make_diff_sim_from_config(
    config,
    device: torch.device,
    hidden_dim: int = 64,
    fund_fixed: bool = False,
    freeze_non_chartist: bool = False,
    integer_shares: bool = False,
) -> DifferentiableChiarellaMarket:
    """
    Build a DifferentiableChiarellaMarket from a MarketConfig, with a freshly
    initialised rule ensemble (callers load micro-trained weights into it).

    fund_fixed : forwarded to MarketMLPEnsemble. The fundamentalist becomes a
        NoisePolicy, so its state_dict keys differ from the micro ensemble's:
        load micro weights with strict=False.
    freeze_non_chartist : forwarded to MarketMLPEnsemble; freezes the
        fundamentalist and noise policies so only the chartist is trained.
    integer_shares : forwarded to DifferentiableChiarellaMarket.
    """
    ensemble = MarketMLPEnsemble(
        input_dim=N_FEATURES,
        hidden_dim=hidden_dim,
        fund_fixed=fund_fixed,
        freeze_non_chartist=freeze_non_chartist,
    )
    classes = trader_classes(config)
    trade_size = per_class(config, "trade_size")
    return DifferentiableChiarellaMarket(
        rule_ensemble=ensemble,
        class_id=torch.tensor([CLASS_TO_ID[c] for c in classes], dtype=torch.long),
        n_traders=config.n_traders,
        q_max=torch.tensor([float(trade_size[c]) for c in classes], dtype=torch.float32),
        impact_strength=config.impact_strength,
        max_inventory=float(config.max_inventory),
        initial_cash=_initial_cash(config),
        trend_window=config.trend_window,
        vol_window=config.vol_window,
        integer_shares=integer_shares,
    ).to(device)


def _initial_cash(config, device: torch.device | None = None) -> torch.Tensor:
    cash = per_class(config, "initial_cash")
    return torch.tensor([float(cash[c]) for c in trader_classes(config)], dtype=torch.float32, device=device)


def make_initial_state(config, device: torch.device) -> SoftMarketState:
    """Build the initial SoftMarketState from a MarketConfig."""
    N = config.n_traders
    log_p0 = torch.tensor(math.log(max(config.initial_price, 1e-6)), device=device)
    return SoftMarketState(
        log_price=log_p0,
        log_fundamental=torch.tensor(math.log(max(config.initial_fundamental, 1e-6)), device=device),
        inventory=torch.full((N,), float(config.initial_inventory), device=device),
        cash=_initial_cash(config, device),
        prev_log_price=log_p0.clone(),
        return_window=torch.zeros(0, device=device),
        prev_agg_demand=torch.zeros((), device=device),
        prev_action=torch.ones(N, device=device),
    )

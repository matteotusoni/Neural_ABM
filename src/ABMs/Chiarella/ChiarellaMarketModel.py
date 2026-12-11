from __future__ import annotations

import math
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ACTION_TO_ID = {"sell": 0, "hold": 1, "buy": 2}
ID_TO_ACTION = {v: k for k, v in ACTION_TO_ID.items()}
CLASS_TO_ID = {"fundamentalist": 0, "chartist": 1, "noise": 2}
ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}
ACTION_NAMES = list(ACTION_TO_ID)
CLASS_NAMES = list(CLASS_TO_ID)
CHARTIST_HISTORY_LAGS = tuple(range(2, 6))
CLASS_FIELD_PREFIX = {"fundamentalist": "fund", "chartist": "chart", "noise": "noise"}


@dataclass
class MarketConfig:
    n_traders: int = 9
    n_fundamentalists: int = 3
    n_chartists: int = 3
    n_noise: int = 3
    time_steps: int = 200
    seed: int = 0
    initial_price: float = 100.0
    initial_fundamental: float = 100.0
    fund_initial_cash: float = 10000.0
    chart_initial_cash: float = 10000.0
    noise_initial_cash: float = 10000.0
    initial_inventory: int = 1
    fund_trade_size: int = 1
    chart_trade_size: int = 1
    noise_trade_size: int = 1
    max_inventory: int = 30
    impact_strength: float = 0.01
    trend_window: int = 5
    vol_window: int = 10
    fundamental_reversion: float = 0.03
    fundamental_vol: float = 0.01
    fundamental_anchor: float = 100.0
    fund_score_coef: float = 5.0
    fund_buy_threshold: float = 0.08
    fund_sell_threshold: float = -0.08
    chart_score_coef: float = 50.0
    chart_buy_threshold: float = 0.08
    chart_sell_threshold: float = -0.08
    noise_buy_prob: float = 1 / 3
    noise_sell_prob: float = 1 / 3
    score_noise_std: float = 0.05

    def validate(self) -> None:
        if self.n_traders < 1:
            raise ValueError("n_traders must be positive")
        counts = [self.n_fundamentalists, self.n_chartists, self.n_noise]
        if any(count < 0 for count in counts):
            raise ValueError("class counts must be non-negative")
        if self.n_traders != sum(counts):
            base = self.n_traders // 3
            remainder = self.n_traders % 3
            counts = [base, base, base]
            for idx in range(remainder):
                counts[idx] += 1
            self.n_fundamentalists, self.n_chartists, self.n_noise = counts


def trader_classes(config: MarketConfig) -> list[str]:
    return (
        ["fundamentalist"] * config.n_fundamentalists
        + ["chartist"] * config.n_chartists
        + ["noise"] * config.n_noise
    )


def per_class(config: MarketConfig, field: str) -> dict[str, float]:
    """Map each class to its ``<prefix>_<field>`` config value, e.g. field="trade_size"."""
    return {cls: getattr(config, f"{prefix}_{field}") for cls, prefix in CLASS_FIELD_PREFIX.items()}


def _safe_std(values: np.ndarray) -> float:
    return float(np.std(values)) if len(values) > 1 else 0.0


def _safe_masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    return float(values[mask].mean())


class ChiarellaMarketABM:
    """
    Chiarella-style market ABM with explicit threshold decision rules.

    Decision rule for each trader:
        score = coef * signal + noise
        if score > buy_threshold  -> buy
        if score < sell_threshold -> sell
        else                      -> hold

    Fundamentalists: signal = log_mispricing = log(fundamental / price)
    Chartists:       signal = trend (rolling mean of log returns)
    Noise traders:   uniform random with fixed buy/sell probabilities

    Market mechanics (fixed, not learned):
        aggregate_demand = sum of executed signed orders
        log(p_{t+1}) = log(p_t) + impact_strength * aggregate_demand / n_traders
    """

    def __init__(self, config: MarketConfig):
        config.validate()
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        classes = trader_classes(config)
        self.trader_class = np.array(classes)
        self.trader_id = np.arange(config.n_traders)
        self.inventory = np.full(config.n_traders, config.initial_inventory, dtype=np.int64)

        self._initial_cash_by_class = per_class(config, "initial_cash")
        self._trade_size_by_class = per_class(config, "trade_size")
        self.initial_cash = np.array(
            [self._initial_cash_by_class[c] for c in classes], dtype=np.float64
        )
        self.cash = self.initial_cash.copy()
        self.prev_action = np.full(config.n_traders, ACTION_TO_ID["hold"], dtype=np.int64)

        self.price = config.initial_price
        self.prev_price = config.initial_price
        self.fundamental = config.initial_fundamental
        self.price_history = [config.initial_price]
        self.return_history = [0.0]
        self.fundamental_history = [config.initial_fundamental]

    def _trend_signal(self) -> float:
        window = self.config.trend_window
        recent = np.array(self.return_history[-window:], dtype=np.float64)
        return float(recent.mean()) if len(recent) else 0.0

    def _vol_signal(self) -> float:
        window = self.config.vol_window
        recent = np.array(self.return_history[-window:], dtype=np.float64)
        return _safe_std(recent)

    def _price_lag_features(self) -> dict[str, float]:
        oldest_price = float(self.price_history[0]) if self.price_history else float(self.price)
        features = {}
        for lag in CHARTIST_HISTORY_LAGS:
            if len(self.price_history) > lag:
                value = float(self.price_history[-(lag + 1)])
            else:
                value = oldest_price
            features[f"price_lag_{lag}"] = value
        return features

    def _return_lag_features(self) -> dict[str, float]:
        features = {}
        for lag in CHARTIST_HISTORY_LAGS:
            if len(self.return_history) >= lag:
                value = float(self.return_history[-lag])
            else:
                value = 0.0
            features[f"return_lag_{lag}"] = value
        return features

    def _update_fundamental(self) -> float:
        cfg = self.config
        shock = self.rng.normal(0.0, cfg.fundamental_vol)
        gap = math.log(max(cfg.fundamental_anchor, 1e-6)) - math.log(max(self.fundamental, 1e-6))
        log_f = math.log(max(self.fundamental, 1e-6)) + cfg.fundamental_reversion * gap + shock
        self.fundamental = float(np.exp(log_f))
        return self.fundamental

    def _global_features(self, t: int) -> dict[str, float]:
        price_return = float(math.log(max(self.price, 1e-6) / max(self.prev_price, 1e-6)))
        trend = self._trend_signal()
        volatility = self._vol_signal()
        mispricing = float(self.fundamental - self.price)
        log_mispricing = float(math.log(max(self.fundamental, 1e-6) / max(self.price, 1e-6)))
        prev_agg_demand = 0.0 if t == 0 else getattr(self, "_last_agg_demand", 0.0)
        return {
            "time": float(t),
            "price": float(self.price),
            "prev_price": float(self.prev_price),
            "return": price_return,
            "trend": trend,
            "volatility": volatility,
            "fundamental": float(self.fundamental),
            "mispricing": mispricing,
            "log_mispricing": log_mispricing,
            "prev_agg_demand": float(prev_agg_demand),
            **self._price_lag_features(),
            **self._return_lag_features(),
        }

    def _chartist_rule(self, trend: float) -> tuple[float, float, float]:
        cfg = self.config
        return cfg.chart_score_coef * trend, cfg.chart_buy_threshold, cfg.chart_sell_threshold

    def _compute_action(
        self,
        trader_class: str,
        log_mispricing: float,
        trend: float,
    ) -> tuple[int, float, float, float, float]:
        """Return (action_id, raw_score, noisy_score, buy_threshold, sell_threshold)."""
        cfg = self.config

        if trader_class == "noise":
            p = self.rng.random()
            if p < cfg.noise_buy_prob:
                action = ACTION_TO_ID["buy"]
            elif p < cfg.noise_buy_prob + cfg.noise_sell_prob:
                action = ACTION_TO_ID["sell"]
            else:
                action = ACTION_TO_ID["hold"]
            return action, 0.0, 0.0, cfg.noise_buy_prob, cfg.noise_sell_prob

        if trader_class == "fundamentalist":
            raw_score = cfg.fund_score_coef * log_mispricing
            buy_thr, sell_thr = cfg.fund_buy_threshold, cfg.fund_sell_threshold
        else:
            raw_score, buy_thr, sell_thr = self._chartist_rule(trend)

        noisy_score = raw_score + self.rng.normal(0.0, cfg.score_noise_std)
        if noisy_score > buy_thr:
            action = ACTION_TO_ID["buy"]
        elif noisy_score < sell_thr:
            action = ACTION_TO_ID["sell"]
        else:
            action = ACTION_TO_ID["hold"]
        return action, raw_score, noisy_score, buy_thr, sell_thr

    def _build_trader_features(self, global_state: dict[str, float]) -> pd.DataFrame:
        # Column-wise construction (no per-trader dicts): with thousands of traders
        # this dominates the step time otherwise.
        wealth = self.cash + self.inventory * self.price
        mean_wealth = max(float(wealth.mean()), 1e-6)
        class_id = np.array([CLASS_TO_ID[cls] for cls in self.trader_class], dtype=np.int64)
        return pd.DataFrame(
            {
                "trader_id": np.asarray(self.trader_id, dtype=np.int64),
                "trader_class": np.asarray(self.trader_class, dtype=object),
                "class_id": class_id,
                "inventory": self.inventory.astype(np.float64),
                "cash": self.cash.astype(np.float64),
                "wealth": wealth.astype(np.float64),
                "inventory_norm": self.inventory / max(self.config.max_inventory, 1),
                "cash_norm": self.cash / np.maximum(self.initial_cash, 1e-6),
                "wealth_norm": wealth / mean_wealth,
                "prev_action": self.prev_action.astype(np.int64),
                "class_fundamentalist": (class_id == 0).astype(np.float64),
                "class_chartist": (class_id == 1).astype(np.float64),
                "class_noise": (class_id == 2).astype(np.float64),
                **{key: float(value) for key, value in global_state.items()},
            }
        )

    def step(self, t: int) -> tuple[pd.DataFrame, dict[str, float]]:
        self._update_fundamental()
        global_state = self._global_features(t)
        features_df = self._build_trader_features(global_state)

        # Signals are market-wide; the per-trader loop only draws each trader's
        # noise, in trader order, so the RNG stream is unchanged.
        log_mispricing = float(global_state["log_mispricing"])
        trend = float(global_state["trend"])
        n = self.config.n_traders
        actions = np.empty(n, dtype=np.int64)
        rule_columns = {
            key: np.empty(n, dtype=np.float64)
            for key in ("score", "noisy_score", "buy_threshold", "sell_threshold")
        }
        for idx, trader_class in enumerate(features_df["trader_class"].to_numpy()):
            action, raw_score, noisy_score, buy_thr, sell_thr = self._compute_action(
                trader_class=str(trader_class),
                log_mispricing=log_mispricing,
                trend=trend,
            )
            actions[idx] = action
            rule_columns["score"][idx] = raw_score
            rule_columns["noisy_score"][idx] = noisy_score
            rule_columns["buy_threshold"][idx] = buy_thr
            rule_columns["sell_threshold"][idx] = sell_thr
        return self.execute_orders(t, global_state, features_df, actions, rule_columns)

    def execute_orders(
        self,
        t: int,
        global_state: dict[str, float],
        features_df: pd.DataFrame,
        actions,
        rule_columns: dict[str, np.ndarray] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        """Apply the traders' actions with the fixed market mechanics and return (micro_df, market_summary)."""
        n = self.config.n_traders
        actions = np.asarray(actions, dtype=np.int64)
        pre_trade_inventory = self.inventory.copy()
        pre_trade_cash = self.cash.copy()

        trade_size = np.array(
            [self._trade_size_by_class[str(cls)] for cls in features_df["trader_class"].to_numpy()],
            dtype=np.int64,
        )
        requested = np.where(
            actions == ACTION_TO_ID["buy"], trade_size,
            np.where(actions == ACTION_TO_ID["sell"], -trade_size, 0),
        ).astype(np.int64)

        # Feasible orders: buys are capped by cash and max_inventory, sells by
        # the inventory held.
        affordable = np.trunc(pre_trade_cash // max(self.price, 1e-6)).astype(np.int64)
        feasible_buy = np.minimum(
            np.minimum(requested, affordable), self.config.max_inventory - pre_trade_inventory
        )
        feasible_sell = -np.minimum(-requested, pre_trade_inventory)
        signed_orders = np.where(
            requested > 0, feasible_buy, np.where(requested < 0, feasible_sell, requested)
        ).astype(np.int64)

        records = features_df.copy()
        for key, values in (rule_columns or {}).items():
            records[key] = values
        records["action"] = actions
        records["action_name"] = np.array([ID_TO_ACTION[a] for a in range(3)], dtype=object)[actions]
        records["requested_size"] = requested
        records["executed_size"] = signed_orders
        records["action_clipped"] = (signed_orders != requested).astype(np.int64)

        agg_demand = int(signed_orders.sum())
        self._last_agg_demand = agg_demand
        volume = int(np.abs(signed_orders).sum())
        class_demands = {
            cls: int(signed_orders[self.trader_class == cls].sum()) for cls in CLASS_NAMES
        }

        self.prev_price = self.price
        log_price = math.log(max(self.price, 1e-6)) + self.config.impact_strength * (
            agg_demand / max(n, 1)
        )
        self.price = float(np.exp(log_price))
        realized_return = float(math.log(max(self.price, 1e-6) / max(self.prev_price, 1e-6)))

        self.inventory = self.inventory + signed_orders
        self.cash = self.cash - signed_orders * self.prev_price
        wealth = self.cash + self.inventory * self.price

        records["next_price"] = float(self.price)
        records["post_inventory"] = self.inventory.astype(np.float64)
        records["post_cash"] = self.cash.astype(np.float64)
        records["post_wealth"] = wealth.astype(np.float64)
        self.prev_action = actions.copy()

        self.price_history.append(self.price)
        self.return_history.append(realized_return)
        self.fundamental_history.append(self.fundamental)

        market_summary = {
            "time": int(t),
            "price": float(self.price),
            "prev_price": float(self.prev_price),
            "return": realized_return,
            "trend": float(global_state["trend"]),
            "volatility": float(global_state["volatility"]),
            "fundamental": float(self.fundamental),
            "mispricing": float(self.fundamental - self.price),
            "aggregate_signed_demand": int(agg_demand),
            **{f"demand_{cls}": class_demands[cls] for cls in CLASS_NAMES},
            **{
                f"avg_inventory_{cls}": _safe_masked_mean(self.inventory, self.trader_class == cls)
                for cls in CLASS_NAMES
            },
            **{
                f"avg_wealth_{cls}": _safe_masked_mean(wealth, self.trader_class == cls)
                for cls in CLASS_NAMES
            },
            "total_volume": int(volume),
        }
        return records, market_summary

    def simulate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        micro_frames = []
        market_rows = []
        for t in range(self.config.time_steps):
            micro_df, market_row = self.step(t)
            micro_frames.append(micro_df.assign(run=self.config.seed))
            market_rows.append({"run": self.config.seed, **market_row})
        return pd.concat(micro_frames, ignore_index=True), pd.DataFrame(market_rows)


def save_simulation(abm: ChiarellaMarketABM, out_dir: str, save_plots: bool = True) -> tuple[str, str]:
    seed = abm.config.seed
    micro_df, market_df = abm.simulate()

    os.makedirs(out_dir, exist_ok=True)
    micro_path = os.path.join(out_dir, f"market_micro_run_{seed}.csv")
    market_path = os.path.join(out_dir, f"market_macro_run_{seed}.csv")
    micro_df.to_csv(micro_path, index=False)
    market_df.to_csv(market_path, index=False)

    if save_plots:
        plot_market_dynamics(market_df, os.path.join(out_dir, f"market_dynamics_run_{seed}.png"))
        plot_trader_actions(micro_df, os.path.join(out_dir, f"trader_actions_run_{seed}.png"))
        plot_price_fundamental(market_df, os.path.join(out_dir, f"price_fundamental_run_{seed}.png"))

    return micro_path, market_path


def run_market_simulation(config_dict: dict, out_dir: str, save_plots: bool = True) -> tuple[str, str]:
    return save_simulation(ChiarellaMarketABM(MarketConfig(**config_dict)), out_dir, save_plots)


def plot_market_dynamics(market_df: pd.DataFrame, outpath: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(market_df["time"], market_df["price"], label="Price")
    axes[0, 0].plot(market_df["time"], market_df["fundamental"], label="Fundamental", linestyle="--")
    axes[0, 0].set_title("Price vs Fundamental Value")
    axes[0, 0].set_xlabel("Time")
    axes[0, 0].set_ylabel("Value")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(market_df["time"], market_df["return"], color="orange")
    axes[0, 1].set_title("Price Returns")
    axes[0, 1].set_xlabel("Time")
    axes[0, 1].set_ylabel("Return")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(market_df["time"], market_df["aggregate_signed_demand"], color="green")
    axes[1, 0].set_title("Aggregate Signed Demand")
    axes[1, 0].set_xlabel("Time")
    axes[1, 0].set_ylabel("Demand")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(market_df["time"], market_df["total_volume"], color="red")
    axes[1, 1].set_title("Trading Volume")
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].set_ylabel("Volume")
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_trader_actions(micro_df: pd.DataFrame, outpath: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    classes = ["fundamentalist", "chartist", "noise"]
    for i, cls in enumerate(classes):
        sub_df = micro_df[micro_df["trader_class"] == cls]
        if len(sub_df) > 0:
            actions = sub_df["action_name"].value_counts()
            axes[i].bar(actions.index, actions.values)
            axes[i].set_title(f"{cls.capitalize()} Actions")
            axes[i].set_ylabel("Count")
            axes[i].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_price_fundamental(market_df: pd.DataFrame, outpath: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(market_df["time"], market_df["price"], label="Price", linewidth=2)
    ax.plot(market_df["time"], market_df["fundamental"], label="Fundamental", linewidth=2, linestyle="--")
    ax.fill_between(
        market_df["time"],
        market_df["price"],
        market_df["fundamental"],
        where=(market_df["price"] > market_df["fundamental"]),
        color="red",
        alpha=0.3,
        label="Overvaluation",
    )
    ax.fill_between(
        market_df["time"],
        market_df["price"],
        market_df["fundamental"],
        where=(market_df["price"] < market_df["fundamental"]),
        color="blue",
        alpha=0.3,
        label="Undervaluation",
    )
    ax.set_title("Price vs Fundamental Value with Mispricing")
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


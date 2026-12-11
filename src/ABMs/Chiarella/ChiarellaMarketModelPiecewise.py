from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ABMs.Chiarella.ChiarellaMarketModel import (
    ChiarellaMarketABM,
    MarketConfig,
    save_simulation,
)


@dataclass
class MarketPiecewiseConfig(MarketConfig):
    """MarketConfig plus the macro-target chartist parameters."""

    max_inventory: int = 20
    trend_demand_beta: float = 30.0
    trend_demand_theta: float = 0.005
    trend_buy_threshold: float = 0.08
    trend_sell_threshold: float = -0.08
    chartist_negate: bool = True
    trend_demand_negate: bool = False
    trend_takeprofit_mstar: float = 0.0

    def validate(self) -> None:
        super().validate()
        if self.trend_demand_beta <= 0.0:
            raise ValueError("trend_demand_beta must be positive")
        if self.trend_demand_theta <= 0.0:
            raise ValueError("trend_demand_theta must be positive")
        if self.trend_buy_threshold < 0.0:
            raise ValueError("trend_buy_threshold must be non-negative")
        if self.trend_sell_threshold > 0.0:
            raise ValueError("trend_sell_threshold must be non-positive")
        if self.trend_takeprofit_mstar < 0.0:
            raise ValueError("trend_takeprofit_mstar must be non-negative")


class ChiarellaMarketABMPiecewise(ChiarellaMarketABM):
    """
    Chiarella market with a different chartist rule (the macro-target ABM).
    The rule is selected by ``config.chartist_negate``:

    Rule 1 (chartist_negate=True, default): quadratic trend-following score

        score = sign(m_t) * beta * m_t^2 / theta

    or its contrarian counterpart (sign flipped) if ``trend_demand_negate``.
    If ``trend_takeprofit_mstar`` (m*) > 0 the score is instead the
    non-monotone take-profit rule

        score = beta * m_t * (1 - (m_t / m*)^2)

    which follows the trend for |m_t| < m* and turns contrarian beyond it.

    Rule 2 (chartist_negate=False, --opposite_chartist_rule): the standard
    ABM's linear rule with the sign inverted

        score = -chart_score_coef * m_t

    where m_t is the trend. Fundamentalists and noise traders are unchanged.
    """

    config: MarketPiecewiseConfig

    def _trend_demand_score(self, trend: float) -> float:
        cfg = self.config
        if cfg.trend_takeprofit_mstar > 0.0:
            score = cfg.trend_demand_beta * trend * (1.0 - (trend / cfg.trend_takeprofit_mstar) ** 2)
        else:
            score = cfg.trend_demand_beta * trend * abs(trend) / cfg.trend_demand_theta
        return -score if cfg.trend_demand_negate else score

    def _chartist_rule(self, trend: float) -> tuple[float, float, float]:
        cfg = self.config
        if cfg.chartist_negate:
            return self._trend_demand_score(trend), cfg.trend_buy_threshold, cfg.trend_sell_threshold
        return -cfg.chart_score_coef * trend, cfg.chart_buy_threshold, cfg.chart_sell_threshold

    def step(self, t: int) -> tuple[pd.DataFrame, dict[str, float]]:
        micro_df, market_summary = super().step(t)
        is_chartist = micro_df["trader_class"] == "chartist"
        micro_df["trend_piecewise_score"] = micro_df["score"].where(is_chartist)
        return micro_df, market_summary


def run_market_piecewise_simulation(
    config_dict: dict,
    out_dir: str,
    save_plots: bool = True,
) -> tuple[str, str]:
    abm = ChiarellaMarketABMPiecewise(MarketPiecewiseConfig(**config_dict))
    return save_simulation(abm, out_dir, save_plots)

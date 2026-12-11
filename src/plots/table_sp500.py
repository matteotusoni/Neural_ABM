"""Generate the Appendix D tables directly from the S&P 500 job results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


PRETRAINED, MACRO, M2M, PERSISTENCE = "Pretrained", "MacroOnly", "Finetuned", "Persistence"
LABELS = {PRETRAINED: "Pre-trained", MACRO: "Macro-only", M2M: "M2M", PERSISTENCE: "Persistence"}
ONE_STEP = "price_MAE_1step"
ONE_STEP_PCT = "price_MAE_1step_pct"
ROLLOUT = "price_MAE_pct"
N_BOOTSTRAP = 1000


def collect_jobs(root):
    price_errors, responses, deciles = [], {}, {}
    persistence = {}
    for path in sorted(root.glob("*/jobs/seed*_*.json")):
        with path.open() as handle:
            job = json.load(handle)
        if job.get("status") != "ok":
            continue
        ticker, model = job["ticker"], job["model"]
        price_errors.append({"ticker": ticker, "model": model, **{
            metric: job["test"].get(metric, np.nan) for metric in (ONE_STEP, ONE_STEP_PCT, ROLLOUT)
        }})
        baseline = job.get("baselines", {}).get("test", {}).get(PERSISTENCE)
        if baseline is not None and ticker not in persistence:
            persistence[ticker] = {"ticker": ticker, "model": PERSISTENCE, **{
                metric: baseline.get(metric, np.nan) for metric in (ONE_STEP, ONE_STEP_PCT, ROLLOUT)
            }}

        burn_in = job["split"][0]
        signal = np.asarray(job["traders"]["log_mispricing"])[:, burn_in:].ravel()
        probabilities = np.asarray(job["traders"]["probs"])[:, burn_in:, 0]
        net_buy = (probabilities[..., 2] - probabilities[..., 0]).ravel()
        if ticker not in deciles:
            deciles[ticker] = np.quantile(signal, np.linspace(0, 1, 11))[1:-1]
        bins = np.digitize(signal, deciles[ticker])
        means = pd.Series(net_buy).groupby(bins).mean().reindex(range(10))
        responses.setdefault((ticker, model), {})[job["seed"]] = means.to_numpy()
    if not price_errors:
        raise SystemExit(f"No completed S&P 500 jobs found under {root}")
    return pd.DataFrame(price_errors + list(persistence.values())), responses


def fundamentalist_dispersion(responses):
    rng = np.random.default_rng(0)
    rows = []
    groups = sorted(responses, key=lambda group: (group[1], group[0]))
    # The paper resampled chartists before fundamentalists, in model and ticker order.
    for group in groups:
        if group[1] in (MACRO, M2M):
            n_seeds = len(responses[group])
            rng.integers(n_seeds, size=(N_BOOTSTRAP, n_seeds))
    for ticker, model in groups:
        curves = np.array([curve for _, curve in sorted(responses[ticker, model].items())])
        indices = (rng.integers(len(curves), size=(N_BOOTSTRAP, len(curves)))
                   if model in (MACRO, M2M) else None)
        usable_bins = np.isfinite(curves).sum(axis=0) >= 2
        if not usable_bins.any():
            rows.append((ticker, model, np.nan, np.nan))
            continue
        curves = curves[:, usable_bins]
        dispersion = float(np.nanstd(curves, axis=0, ddof=1).mean())
        if indices is None:
            rows.append((ticker, model, dispersion, np.nan))
            continue
        samples = curves[indices]
        valid = np.isfinite(samples).sum(axis=1) >= 2
        std = np.nanstd(np.where(valid[:, None, :], samples, 0), axis=1, ddof=1)
        n_bins = valid.sum(axis=1)
        bootstrap = std.sum(axis=1)[n_bins > 0] / n_bins[n_bins > 0]
        rows.append((ticker, model, dispersion, float(bootstrap.std()) if len(bootstrap) else np.nan))
    return pd.DataFrame(rows, columns=["ticker", "model", "dispersion", "bootstrap_se"]).set_index(["ticker", "model"])


def formatted(mean, uncertainty=np.nan, digits=2):
    if not np.isfinite(mean):
        return "--"
    if not np.isfinite(uncertainty):
        return f"${mean:.{digits}f}$"
    return f"${mean:.{digits}f} \\pm {uncertainty:.{digits}f}$"


def paired_p(values):
    paired = values.reindex(columns=[MACRO, M2M]).dropna()
    if paired.empty:
        return "--"
    if paired[MACRO].equals(paired[M2M]):
        return "$1.00$"
    p = wilcoxon(paired[MACRO], paired[M2M]).pvalue
    if p >= 0.01:
        return f"${p:.2f}$"
    coefficient, exponent = f"{p:.0e}".split("e")
    return f"${coefficient} \\times 10^{{{int(exponent)}}}$"


def write_table(frame, outpath):
    with outpath.open("w") as handle:
        frame.to_latex(handle, escape=False, index_names=False)
    print(f"Saved {outpath}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_root", type=Path, default=Path("real_stock_pe"), help="Directory holding the stock jobs.")
    parser.add_argument("--outdir", type=Path, help="Defaults to <out_root>/tables.")
    parser.add_argument("--paper", action="store_true",
                        help="Use the paper's rebased one-step MAE and population SD for pre-trained price errors.")
    args = parser.parse_args()
    errors, responses = collect_jobs(args.out_root)
    outdir = args.outdir or args.out_root / "tables"
    outdir.mkdir(parents=True, exist_ok=True)

    one_step = ONE_STEP_PCT if not args.paper and errors[ONE_STEP_PCT].notna().all() else ONE_STEP
    one_step_label = r"One step (\%)" if one_step == ONE_STEP_PCT else "One step (rebased units)"
    price_stats = errors.groupby(["ticker", "model"])[[one_step, ROLLOUT]].agg(["mean", "std"])
    dispersion = fundamentalist_dispersion(responses)
    summary = {}
    macro = pd.DataFrame()
    for metric, label in ((one_step, one_step_label), (ROLLOUT, r"Rollout (\%)")):
        metric_mean = price_stats[(metric, "mean")].unstack("model").reindex(columns=LABELS)
        metric_std = price_stats[(metric, "std")].unstack("model").reindex(columns=LABELS)
        summary[label] = {
            LABELS[m]: formatted(metric_mean[m].mean(), metric_mean[m].std(ddof=0 if args.paper and m == PRETRAINED else 1))
            for m in LABELS
        }
        summary[label]["Wilcoxon $p$"] = paired_p(metric_mean)
        for model in (MACRO, M2M, PERSISTENCE):
            column = f"{label} {LABELS[model]}"
            macro[column] = [formatted(mean, sd) for mean, sd in zip(metric_mean[model], metric_std[model])]
        macro.index = metric_mean.index

    means = dispersion["dispersion"].unstack("model").reindex(columns=LABELS)
    std = dispersion["bootstrap_se"].unstack("model").reindex(columns=LABELS)
    summary["Fundamentalist dispersion"] = {
        LABELS[m]: formatted(means[m].mean(), means[m].std(), digits=3) for m in LABELS
    }
    summary["Fundamentalist dispersion"]["Wilcoxon $p$"] = paired_p(means)
    micro = pd.DataFrame({
        LABELS[m]: [formatted(mean, se, digits=3) for mean, se in zip(means[m], std[m])]
        for m in (MACRO, M2M)
    }, index=means.index)
    macro.loc["Mean across stocks"] = [
        summary[label][LABELS[model]] for label in (one_step_label, r"Rollout (\%)")
        for model in (MACRO, M2M, PERSISTENCE)
    ]
    micro.loc["Mean across stocks"] = [summary["Fundamentalist dispersion"][LABELS[m]] for m in (MACRO, M2M)]
    write_table(pd.DataFrame.from_dict(summary, orient="index"), outdir / "sp500_summary.tex")
    write_table(macro, outdir / "sp500_macro.tex")
    write_table(micro, outdir / "sp500_fundamentalists.tex")


if __name__ == "__main__":
    main()

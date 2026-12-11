import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from ABMs.Chiarella.ChiarellaMarketModel import ACTION_NAMES, CLASS_NAMES


def _confusion_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    flat = 3 * np.asarray(y_true, dtype=np.int64) + np.asarray(y_pred, dtype=np.int64)
    return np.bincount(flat, minlength=9).reshape(3, 3)


def _precision_recall_f1(confusion: np.ndarray):
    """Per action (one-vs-rest, from a 3x3 true x predicted confusion
    matrix): precision, recall (= TPR), f1, specificity (= TNR)."""
    total = confusion.sum()
    precision, recall, f1, specificity = [], [], [], []
    for cls in range(3):
        tp = confusion[cls, cls]
        fp = confusion[:, cls].sum() - tp
        fn = confusion[cls, :].sum() - tp
        tn = total - tp - fp - fn
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f = 2 * p * r / max(p + r, 1e-8)
        s = tn / max(tn + fp, 1)
        precision.append(float(p))
        recall.append(float(r))
        f1.append(float(f))
        specificity.append(float(s))
    return precision, recall, f1, specificity


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence between two probability vectors. Bounded [0, 1]."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / np.clip(b[mask], 1e-12, None))))
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _r2(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Coefficient of determination R²."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _multiclass_mcc(confusion: np.ndarray) -> float:
    """Multiclass Matthews Correlation Coefficient (Gorodkin 2004), computed
    from the confusion matrix alone (rows=true, cols=predicted). Reduces to
    the standard binary MCC for 2 classes. Range [-1, 1]; 0 = random,
    1 = perfect, matches sklearn.metrics.matthews_corrcoef's multiclass value."""
    c_mat = confusion.astype(np.float64)
    n_samples = c_mat.sum()
    if n_samples == 0:
        return float("nan")
    correct = float(np.trace(c_mat))
    true_counts = c_mat.sum(axis=1)
    pred_counts = c_mat.sum(axis=0)
    cov_tp = correct * n_samples - float(np.dot(true_counts, pred_counts))
    cov_tt = n_samples ** 2 - float(np.dot(true_counts, true_counts))
    cov_pp = n_samples ** 2 - float(np.dot(pred_counts, pred_counts))
    denom = np.sqrt(cov_tt * cov_pp)
    return float(cov_tp / denom) if denom > 0 else 0.0


def _brier_score(probs: np.ndarray, y_true: np.ndarray, n_classes: int = 3) -> float:
    """Multiclass Brier score (Brier, 1950): mean over samples of the summed
    squared error between predicted probabilities and the one-hot label.
    Range [0, 2]; 0 = perfect."""
    if y_true.size == 0:
        return float("nan")
    onehot = np.zeros_like(probs)
    onehot[np.arange(y_true.shape[0]), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def _brier_per_action(probs: np.ndarray, y_true: np.ndarray, n_classes: int = 3) -> list[float]:
    """One-vs-rest Brier score per action: mean over samples of
    (p_action - 1[y == action])^2. Range [0, 1]; sums to the multiclass Brier."""
    if y_true.size == 0:
        return [float("nan")] * n_classes
    onehot = np.zeros_like(probs)
    onehot[np.arange(y_true.shape[0]), y_true] = 1.0
    return np.mean((probs - onehot) ** 2, axis=0).astype(float).tolist()


def _balanced_action_weights(actions: np.ndarray, strength: float) -> torch.Tensor:
    """
    Build smoothed inverse-frequency action weights.

    `strength=0` returns uniform weights. Larger values upweight rare buy/sell
    events so threshold learning is less dominated by abundant holds.
    """
    counts = np.bincount(np.asarray(actions, dtype=np.int64), minlength=3).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv = counts.sum() / counts
    inv = inv / inv.mean()
    weights = (1.0 - strength) + strength * inv
    return torch.tensor(weights.astype(np.float32))


def _dataset_tensors(dataset, device) -> dict[str, torch.Tensor]:
    """All MarketMicroDataset columns as tensors on `device`, keyed like its items."""
    return {
        "features": dataset.x.to(device),
        "action": dataset.y.to(device),
        "class_id": dataset.class_id.to(device),
        "score": dataset.score.to(device),
        "signed_order": dataset.signed_order.to(device),
        "run": dataset.run.to(device),
        "time": dataset.time.to(device),
    }


def _iter_batches(tensors: dict[str, torch.Tensor], batch_size: int, shuffle: bool = False):
    """Yield mini-batches by slicing pre-loaded tensors (no DataLoader / per-item collate)."""
    n = len(tensors["action"])
    order = torch.randperm(n, device=tensors["action"].device) if shuffle else None
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size] if shuffle else slice(start, start + batch_size)
        yield {key: value[idx] for key, value in tensors.items()}


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of values[mask], 0 when the mask is empty, without a host sync."""
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


class _EpochStats:
    """On-device running sums for the per-epoch JSD and score R², synced once in `result`."""

    def __init__(self, device):
        self.probs_sum = torch.zeros(3, dtype=torch.float64, device=device)
        self.action_counts = torch.zeros(3, dtype=torch.float64, device=device)
        # sum(t), sum(t^2), sum((t - p)^2) of the score regression over score_n samples
        self.score_sums = torch.zeros(3, dtype=torch.float64, device=device)
        self.score_n = 0

    def update(self, probs, y, score_pred=None, score_true=None) -> None:
        self.probs_sum += probs.detach().sum(dim=0).double()
        self.action_counts += torch.bincount(y, minlength=3).double()
        if score_pred is not None:
            t = score_true.double()
            p = score_pred.detach().double()
            self.score_sums += torch.stack([t.sum(), (t * t).sum(), ((t - p) ** 2).sum()])
            self.score_n += t.numel()

    def result(self) -> tuple[float, float]:
        """JSD between mean predicted and empirical action frequencies, and score R²."""
        probs_sum = self.probs_sum.cpu().numpy()
        counts = self.action_counts.cpu().numpy()
        n = max(counts.sum(), 1.0)
        jsd = _jsd(probs_sum / n, counts / n)
        sum_t, sum_t2, ss_res = self.score_sums.cpu().numpy()
        ss_tot = sum_t2 - sum_t ** 2 / self.score_n if self.score_n > 0 else 0.0
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        return jsd, float(r2)


def _calibration(prob: np.ndarray, truth: np.ndarray, n_bins: int = 10) -> list[dict]:
    rows = []
    prob = np.asarray(prob)
    truth = np.asarray(truth)
    for idx in range(n_bins):
        lo = idx / n_bins
        hi = (idx + 1) / n_bins
        mask = (prob >= lo) & (prob < hi if idx < n_bins - 1 else prob <= hi)
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin_left": float(lo),
                "bin_right": float(hi),
                "predicted": float(prob[mask].mean()),
                "observed": float(truth[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return rows


def _per_run_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_ids: np.ndarray,
    run_ids: np.ndarray,
) -> dict:
    metrics = {}
    for run_id in np.unique(run_ids):
        run_mask = run_ids == run_id
        run_metrics = {
            "n_samples": int(run_mask.sum()),
            "accuracy": float((y_true[run_mask] == y_pred[run_mask]).mean()),
            "class_metrics": {},
        }
        for class_id, class_name in enumerate(CLASS_NAMES):
            mask = run_mask & (class_ids == class_id)
            if not mask.any():
                continue
            confusion = _confusion_from_arrays(y_true[mask], y_pred[mask])
            precision, recall, f1, specificity = _precision_recall_f1(confusion)
            event_metrics = {}
            for action_id, action_name in enumerate(ACTION_NAMES):
                true_event = y_true[mask] == action_id
                predicted_event = y_pred[mask] == action_id
                event_metrics[action_name] = {
                    "accuracy": float((true_event == predicted_event).mean()),
                    "precision": precision[action_id],
                    "recall": recall[action_id],
                    "f1": f1[action_id],
                    "specificity": specificity[action_id],
                    "n_true": int(true_event.sum()),
                    "n_predicted": int(predicted_event.sum()),
                }
            run_metrics["class_metrics"][class_name] = {
                "n_samples": int(mask.sum()),
                "accuracy": float((y_true[mask] == y_pred[mask]).mean()),
                "mcc": _multiclass_mcc(confusion),
                "brier": _brier_score(probs[mask], y_true[mask]),
                "events": event_metrics,
            }
        metrics[str(int(run_id))] = run_metrics
    return metrics


def evaluate_rule_learner(
    model,
    dataset,
    device,
    true_params: dict | None = None,
    batch_size: int = 8192,
) -> dict:
    """
    Evaluate the rule ensemble on a dataset.

    Parameters
    ----------
    model       : MarketMLPEnsemble
    dataset     : MarketMicroDataset
    device
    true_params : dict with keys 'fundamentalist', 'chartist', 'noise'
                  holding the ABM's ground-truth rule parameters. If
                  provided, learned-vs-true parameter errors are computed.
    """
    tensors = _dataset_tensors(dataset, device)
    model.eval()

    y_true_all, y_pred_all, class_ids_all, run_ids_all = [], [], [], []
    probs_max_all, conf_hits_all, probs_all = [], [], []
    scores_pred_all, scores_true_all, score_class_ids_all = [], [], []
    total_nll = 0.0
    total_n = 0

    with torch.no_grad():
        for batch in _iter_batches(tensors, batch_size):
            x = batch["features"]
            y = batch["action"]
            cls = batch["class_id"]

            probs = model.forward_probs(x, cls)
            probs = probs.clamp(min=1e-8)
            nll = F.nll_loss(torch.log(probs), y, reduction="sum")
            pred = torch.multinomial(probs, num_samples=1).squeeze(-1)
            total_nll += float(nll.item())
            total_n += int(y.numel())

            y_true_all.append(y.cpu().numpy())
            y_pred_all.append(pred.cpu().numpy())
            class_ids_all.append(cls.cpu().numpy())
            run_ids_all.append(batch["run"].cpu().numpy())
            pm = probs.max(dim=-1).values.cpu().numpy()
            probs_max_all.append(pm)
            conf_hits_all.append((pred == y).float().cpu().numpy())
            probs_all.append(probs.cpu().numpy())

            batch_score_pred = torch.zeros(x.shape[0], device=device)
            batch_score_true = batch["score"]
            batch_score_valid = torch.zeros(x.shape[0], dtype=torch.bool, device=device)
            for cid in cls.unique():
                cmask = cls == cid
                learner = model.get_learner(int(cid.item()))
                if hasattr(learner, "compute_score"):
                    x_sel = model.select_class_features(x[cmask], int(cid.item()))
                    batch_score_pred[cmask] = learner.compute_score(x_sel)
                    batch_score_valid[cmask] = True
            if batch_score_valid.any():
                scores_pred_all.append(batch_score_pred[batch_score_valid].cpu().numpy())
                scores_true_all.append(batch_score_true[batch_score_valid].cpu().numpy())
                score_class_ids_all.append(cls[batch_score_valid].cpu().numpy())

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)
    class_ids = np.concatenate(class_ids_all)
    run_ids = np.concatenate(run_ids_all)
    probs_max = np.concatenate(probs_max_all)
    conf_hits = np.concatenate(conf_hits_all)
    probs_arr = np.concatenate(probs_all)
    scores_pred = np.concatenate(scores_pred_all) if scores_pred_all else np.zeros(1, dtype=np.float64)
    scores_true = np.concatenate(scores_true_all) if scores_true_all else np.zeros(1, dtype=np.float64)
    score_class_ids = (
        np.concatenate(score_class_ids_all) if score_class_ids_all else np.zeros(1, dtype=np.int64)
    )
    confusion = _confusion_from_arrays(y_true, y_pred)
    precision, recall, f1, specificity = _precision_recall_f1(confusion)

    pred_freq = probs_arr.mean(axis=0)
    true_freq = np.array([(y_true == i).mean() for i in range(3)])

    metrics = {
        "nll": float(total_nll / max(total_n, 1)),
        "accuracy": float((y_true == y_pred).mean()),
        "confusion_matrix": confusion.tolist(),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "mcc": _multiclass_mcc(confusion),
        "brier": _brier_score(probs_arr, y_true),
        "calibration": _calibration(probs_max, conf_hits),
        "jsd": float(_jsd(pred_freq, true_freq)),
        "score_r2": float(_r2(scores_pred, scores_true)),
        "predicted_action_frequencies": pred_freq.tolist(),
        "true_action_frequencies": true_freq.tolist(),
        "class_metrics": {},
        "per_run_metrics": _per_run_classification_metrics(y_true, y_pred, probs_arr, class_ids, run_ids),
        "learned_params": model.get_all_params(),
    }

    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = class_ids == class_id
        if mask.sum() == 0:
            continue
        cls_pred_freq = probs_arr[mask].mean(axis=0)
        cls_true_freq = np.array([(y_true[mask] == i).mean() for i in range(3)])
        cls_conf = _confusion_from_arrays(y_true[mask], y_pred[mask])
        cls_prec, cls_rec, cls_f1, cls_spec = _precision_recall_f1(cls_conf)
        cls_action_accuracy = [
            float(((y_true[mask] == a) == (y_pred[mask] == a)).mean()) for a in range(3)
        ]
        cls_score_r2 = (
            float(_r2(scores_pred[score_class_ids == class_id], scores_true[score_class_ids == class_id]))
            if class_name != "noise" and np.any(score_class_ids == class_id)
            else None
        )
        metrics["class_metrics"][class_name] = {
            "nll": float(-np.log(probs_arr[mask][np.arange(mask.sum()), y_true[mask]].clip(1e-8)).mean()),
            "accuracy": float((y_true[mask] == y_pred[mask]).mean()),
            "action_accuracy": cls_action_accuracy,
            "confusion_matrix": cls_conf.tolist(),
            "precision": cls_prec,
            "recall": cls_rec,
            "f1": cls_f1,
            "specificity": cls_spec,
            "mcc": _multiclass_mcc(cls_conf),
            "brier": _brier_score(probs_arr[mask], y_true[mask]),
            "brier_per_action": _brier_per_action(probs_arr[mask], y_true[mask]),
            "calibration": _calibration(probs_max[mask], conf_hits[mask]),
            "jsd": float(_jsd(cls_pred_freq, cls_true_freq)),
            "score_r2": cls_score_r2,
            "predicted_action_frequencies": cls_pred_freq.tolist(),
            "true_action_frequencies": cls_true_freq.tolist(),
        }

    if true_params is not None:
        learned = model.get_all_params()
        comparison = {}
        for cls_name in CLASS_NAMES:
            lp = learned.get(cls_name, {})
            tp = true_params.get(cls_name, {})
            entry = {"learned": lp, "true": tp, "error": {}}
            for key in tp:
                if key in lp:
                    entry["error"][key] = float(abs(lp[key] - tp[key]))
            comparison[cls_name] = entry
        metrics["threshold_comparison"] = comparison

    return metrics


def collect_score_action_samples(
    model,
    dataset,
    device,
    batch_size: int = 8192,
) -> dict:
    """
    Per-sample (score, true action, predicted action) arrays for the
    score-vs-action diagnostic plots. `score` is the ABM-logged decision
    score. Classes whose learner is a NoisePolicy are skipped, since their
    predictions do not depend on the input.

    Returns {class_name: {"score", "true_action", "pred_action"}} as numpy arrays.
    """
    from Chiarella.models.mlp import NoisePolicy

    tensors = _dataset_tensors(dataset, device)
    model.eval()

    scored_classes = {
        name for cid, name in enumerate(CLASS_NAMES)
        if not isinstance(model.get_learner(cid), NoisePolicy)
    }
    per_class = {name: {"score": [], "true_action": [], "pred_action": []} for name in CLASS_NAMES}

    with torch.no_grad():
        for batch in _iter_batches(tensors, batch_size):
            x = batch["features"]
            y = batch["action"]
            cls = batch["class_id"]
            score = batch["score"]

            probs = model.forward_probs(x, cls).clamp(min=1e-8)
            pred = torch.multinomial(probs, num_samples=1).squeeze(-1)

            for class_id, class_name in enumerate(CLASS_NAMES):
                if class_name not in scored_classes:
                    continue
                mask = cls == class_id
                if not mask.any():
                    continue
                per_class[class_name]["score"].append(score[mask].cpu().numpy())
                per_class[class_name]["true_action"].append(y[mask].cpu().numpy())
                per_class[class_name]["pred_action"].append(pred[mask].cpu().numpy())

    return {
        class_name: {
            key: (np.concatenate(vals) if vals else np.zeros(0))
            for key, vals in fields.items()
        }
        for class_name, fields in per_class.items()
        if class_name in scored_classes
    }


def sweep_response_curve(
    learner,
    base_features: torch.Tensor,
    feature_index: int,
    signal_values: np.ndarray,
    device,
) -> np.ndarray:
    """
    Evaluate learner.forward_probs() over a synthetic sweep of one feature
    dimension, holding every other feature fixed at base_features.

    Returns [K, 3] probabilities (sell, hold, buy), K = len(signal_values).
    """
    learner.eval()
    signal_t = torch.as_tensor(signal_values, dtype=base_features.dtype, device=device)
    x = base_features.to(device).unsqueeze(0).repeat(signal_t.shape[0], 1).clone()
    x[:, feature_index] = signal_t
    with torch.no_grad():
        probs = learner.forward_probs(x)
    return probs.cpu().numpy()


def _threshold_rule_response(score: np.ndarray, buy_threshold: float, sell_threshold: float) -> np.ndarray:
    action = np.where(score > buy_threshold, 2, np.where(score < sell_threshold, 0, 1))
    probs = np.zeros((len(score), 3))
    probs[np.arange(len(score)), action] = 1.0
    return probs


def true_linear_rule_response(
    signal_values: np.ndarray,
    coef: float,
    buy_threshold: float,
    sell_threshold: float,
) -> np.ndarray:
    """
    Deterministic sell/hold/buy step function for a linear score = coef *
    signal rule (fundamentalist, or the "opposite" chartist rule with coef
    = -chart_score_coef). Returns [K, 3] one-hot probabilities.
    """
    score = coef * np.asarray(signal_values, dtype=float)
    return _threshold_rule_response(score, buy_threshold, sell_threshold)


def true_piecewise_chartist_response(
    signal_values: np.ndarray,
    beta: float,
    theta: float,
    buy_threshold: float,
    sell_threshold: float,
) -> np.ndarray:
    """
    Deterministic sell/hold/buy step function for the quadratic trend-demand
    chartist rule (ChiarellaMarketABMPiecewise._trend_demand_score); pass a
    negative beta for the sign-flipped variant. Returns
    [K, 3] one-hot probabilities.
    """
    trend = np.asarray(signal_values, dtype=float)
    return _threshold_rule_response(beta * trend * np.abs(trend) / theta, buy_threshold, sell_threshold)


def train_rule_ensemble(
    model,
    train_dataset,
    test_dataset,
    device,
    epochs: int = 50,
    lr: float = 3e-4,
    batch_size: int = 512,
    true_params: dict | None = None,
    lambda_score: float = 1.0,
    lambda_order: float = 0.5,
    lambda_score_fund: float = 3.0,
    lambda_order_fund: float = 1.5,
    fund_action_reweight: float = 0.75,
    lambda_order_chart: float = 1.0,
    chart_action_reweight: float = 0.5,
    lambda_rule: float = 1.0,
    rule_margin: float = 0.01,
    lr_schedule: str = "cosine",
    lr_min_factor: float = 0.01,
) -> tuple:
    """
    Train the MarketMLPEnsemble, each class learner on its own class's data.

    Loss = weighted_NLL(action) + score_regression + order_regression + rule_margin_loss

    weighted_NLL     : NLL with inverse-frequency action weights, so rare
                       buy/sell samples are not dominated by holds.
    score_regression : MSE between compute_score(x) and the ABM-logged score
                       (score-based learners only).
    order_regression : MSE between (p_buy - p_sell) and the executed order size.
    rule_margin_loss : pushes the learned score into the buy / hold / sell
                       region of each sample (score-based learners only).

    The best epoch per class is selected on `test_dataset` NLL.

    Returns
    -------
    (model, history, test_metrics)
    """
    from Chiarella.utilities.data_reader import MarketMicroDataset, FEATURE_COLUMNS

    reweight = {"fundamentalist": fund_action_reweight, "chartist": chart_action_reweight}
    order_weights = {"fundamentalist": lambda_order_fund, "chartist": lambda_order_chart}

    train_splits = {}
    test_splits = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        train_splits[class_name] = train_dataset.frame[
            train_dataset.frame["class_id"] == class_id
        ].copy()
        test_splits[class_name] = test_dataset.frame[
            test_dataset.frame["class_id"] == class_id
        ].copy()

    # Per-class splits live on `device` and are batched by slicing: with thousands
    # of agents the micro dataset has millions of rows, and a DataLoader's per-item
    # collate (plus a host sync per batch) would dominate the runtime.
    train_tensors, test_tensors, optimizers, schedulers = {}, {}, {}, {}
    action_weights = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        if len(train_splits[class_name]) == 0:
            print(f"Warning: no training data for {class_name}")
            continue
        train_ds = MarketMicroDataset(train_splits[class_name], FEATURE_COLUMNS)
        test_ds = MarketMicroDataset(test_splits[class_name], FEATURE_COLUMNS)
        train_tensors[class_name] = _dataset_tensors(train_ds, device)
        test_tensors[class_name] = _dataset_tensors(test_ds, device)
        learner = model.get_learner(class_id)
        if hasattr(learner, "set_normalization"):
            x_sel = model.select_class_features(train_ds.x, class_id)
            learner.set_normalization(x_sel.mean(dim=0), x_sel.std(dim=0))
        optimizers[class_name] = torch.optim.Adam(learner.parameters(), lr=lr, weight_decay=1e-5)
        if lr_schedule == "cosine":
            schedulers[class_name] = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizers[class_name], T_max=epochs, eta_min=lr * lr_min_factor
            )
        action_weights[class_name] = _balanced_action_weights(
            train_splits[class_name]["action"].to_numpy(),
            strength=reweight.get(class_name, 0.0),
        ).to(device)

    history = {
        cls: {"train_loss": [], "test_nll": [], "train_jsd": [], "test_jsd": [], "train_r2": [], "test_r2": []}
        for cls in CLASS_NAMES
    }
    best_states = {cls: None for cls in CLASS_NAMES}
    best_nlls = {cls: float("inf") for cls in CLASS_NAMES}

    for epoch in range(epochs):
        for class_id, class_name in enumerate(CLASS_NAMES):
            if class_name not in train_tensors:
                continue

            learner = model.get_learner(class_id)
            optimizer = optimizers[class_name]
            trainable = any(p.requires_grad for p in learner.parameters())

            learner.train()
            total_loss = torch.zeros((), dtype=torch.float64, device=device)
            total_n = 0
            train_stats = _EpochStats(device)

            for batch in _iter_batches(train_tensors[class_name], batch_size, shuffle=True):
                x = batch["features"]
                y = batch["action"]
                cls_tensor = torch.full((x.shape[0],), class_id, dtype=torch.long, device=device)
                x_sel = model.select_class_features(x, class_id)

                probs = model.forward_probs(x, cls_tensor).clamp(min=1e-8)
                loss = F.nll_loss(torch.log(probs), y, weight=action_weights[class_name])
                pred_score = None

                if lambda_score > 0 and class_name != "noise" and hasattr(learner, "compute_score"):
                    target_score = batch["score"]
                    pred_score = learner.compute_score(x_sel)
                    loss = loss + lambda_score_fund * F.mse_loss(pred_score, target_score)

                    if lambda_rule > 0:
                        theta_sell, theta_buy = learner._thresholds()
                        margin = rule_margin
                        # Masked means (0 for an action absent from the batch) avoid a
                        # host sync per batch from `mask.any()`.
                        buy_term = F.relu((theta_buy + margin) - pred_score).pow(2)
                        sell_term = F.relu(pred_score - (theta_sell - margin)).pow(2)
                        hold_term = (
                            F.relu(pred_score - (theta_buy - margin)).pow(2)
                            + F.relu((theta_sell + margin) - pred_score).pow(2)
                        )
                        rule_loss = (
                            _masked_mean(buy_term, y == 2)
                            + _masked_mean(sell_term, y == 0)
                            + _masked_mean(hold_term, y == 1)
                        )
                        loss = loss + lambda_rule * rule_loss

                if lambda_order > 0:
                    target_order = batch["signed_order"]
                    soft_order = probs[:, 2] - probs[:, 0]
                    order_weight = order_weights.get(class_name, lambda_order)
                    loss = loss + order_weight * F.mse_loss(soft_order, target_order)

                if class_name == "noise":
                    entropy = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1).mean()
                    loss = loss - 0.1 * entropy

                if trainable:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
                    optimizer.step()

                total_loss += loss.detach().double() * y.numel()
                total_n += int(y.numel())
                train_stats.update(
                    probs, y,
                    *((pred_score, target_score) if pred_score is not None else ()),
                )

            current_lr = optimizer.param_groups[0]["lr"]
            if class_name in schedulers:
                schedulers[class_name].step()

            train_loss = float(total_loss.item()) / max(total_n, 1)
            train_jsd, train_r2 = train_stats.result()

            learner.eval()
            test_loss = torch.zeros((), dtype=torch.float64, device=device)
            test_n = 0
            test_stats = _EpochStats(device)

            with torch.no_grad():
                for batch in _iter_batches(test_tensors[class_name], max(batch_size, 8192)):
                    x = batch["features"]
                    y = batch["action"]
                    cls_tensor = torch.full(
                        (x.shape[0],), class_id, dtype=torch.long, device=device
                    )
                    x_sel = model.select_class_features(x, class_id)
                    probs = model.forward_probs(x, cls_tensor).clamp(min=1e-8)
                    loss = F.nll_loss(torch.log(probs), y, reduction="sum")
                    test_loss += loss.double()
                    test_n += int(y.numel())
                    if class_name != "noise" and hasattr(learner, "compute_score"):
                        test_stats.update(probs, y, learner.compute_score(x_sel), batch["score"])
                    else:
                        test_stats.update(probs, y)

            test_nll = float(test_loss.item()) / max(test_n, 1)
            test_jsd, test_r2 = test_stats.result()

            epoch_stats = {
                "train_loss": train_loss, "test_nll": test_nll,
                "train_jsd": train_jsd, "test_jsd": test_jsd,
                "train_r2": train_r2, "test_r2": test_r2,
            }
            for key, value in epoch_stats.items():
                history[class_name][key].append(float(value))

            if test_nll < best_nlls[class_name]:
                best_nlls[class_name] = test_nll
                best_states[class_name] = {
                    k: v.detach().cpu().clone()
                    for k, v in learner.state_dict().items()
                }

            if epoch % 10 == 0:
                lp = model.get_learner(class_id).get_params()
                param_str = "  ".join(f"{k}={v:.4f}" for k, v in lp.items())
                print(
                    f"Epoch {epoch:03d} [{class_name:14s}] lr={current_lr:.2e}  "
                    f"train_nll={train_loss:.4f}  test_nll={test_nll:.4f}  "
                    f"train_jsd={train_jsd:.3e}  test_jsd={test_jsd:.3e}  "
                    f"train_r2={train_r2:.3f}  test_r2={test_r2:.3f}  "
                    f"params: {param_str}"
                )

    for class_id, class_name in enumerate(CLASS_NAMES):
        if best_states[class_name] is not None:
            model.get_learner(class_id).load_state_dict(best_states[class_name])

    test_metrics = evaluate_rule_learner(model, test_dataset, device, true_params=true_params)
    return model, history, test_metrics


def save_json(data: object, outpath: str) -> None:
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    with open(outpath, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)

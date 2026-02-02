import json, math, os
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyspark.sql import functions as F_spark, SparkSession, Window
import pickle as pkl
from scipy.stats import spearmanr
from typing import Tuple, List
from tqdm import tqdm
from pyspark.ml.linalg import SparseVector
from omegaconf import DictConfig, OmegaConf
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from src.utils import set_seed, split_into_n, add_aggreg_score, seed_from_string
from src.metrics.metrics import pairwise_agreement_stats, calculate_average_list, obtain_ci_spearmanr
import random, wandb

DEFAULT_EPS = 1e-10
PADDED_Y_VALUE = -1

#### helpers ####

def create_tensors_from_pivotted(pivot_train, pivot_test, pivot_full, model_name_column):
    """
    Converts pivotted dataframes into tensors and rank lists for training ranknet
    """
    
    # NOTE: if it doesn't work, try reranking after

    # tensor conversion
    numeric_train = pivot_train.drop(columns=[model_name_column, "rank"])
    numeric_test = pivot_test.drop(columns=[model_name_column, "rank"])
    numeric_full = pivot_full.drop(columns=[model_name_column, "rank"])
    train_tensor = torch.tensor(numeric_train.to_numpy(), dtype=torch.float32)
    test_tensor = torch.tensor(numeric_test.to_numpy(), dtype=torch.float32)
    full_tensor = torch.tensor(numeric_full.to_numpy(), dtype=torch.float32)

    # obtain rankings
    rank_train = pivot_train["rank"].to_list()
    rank_test = pivot_test["rank"].to_list()
    rank_full = pivot_full["rank"].to_list()

    return train_tensor, rank_train, test_tensor, rank_test, full_tensor, rank_full

def evaluate_rank_predictions(model, model_name_column, train_tensor, test_tensor, pivot_train, pivot_test, tie_policy):
    """
    Evaluates rank predictions from trained chosen model
    """

    # evaluating model
    scores_train = model(train_tensor.to(device="cuda", dtype=torch.float32)).detach().cpu().numpy()
    scores_test = model(test_tensor.to(device="cuda", dtype=torch.float32)).detach().cpu().numpy()

    print(f"scores_test: {scores_test}")
    if not np.all(np.isfinite(scores_test)):
        raise ValueError("non-finite scores_test from model")
    
    # adding predicted rank to test dataset
    test_final_df = pivot_test[[model_name_column, "rank"]]
    test_final_df["predicted_scores"] = scores_test
    test_final_df["predicted_rank"] = test_final_df["predicted_scores"].rank(method="dense", ascending=False).astype(int)

    # adding predicted rank from training-only scores
    train_scores_df = pivot_train[[model_name_column, "rank"]]
    train_scores_df["predicted_scores"] = scores_train
    train_scores_df["predicted_rank"] = train_scores_df["predicted_scores"].rank(method="dense", ascending=False).astype(int)
    
    # obtaining prob of correctly ranking model
    test_prob = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy)
    train_prob = pairwise_agreement_stats(train_scores_df, "rank", "predicted_rank", tie_policy)
    logging.info(f"test pairwise agreement stats: {test_prob['prob'].iloc[0]}")
    logging.info(f"train pairwise agreement stats: {train_prob['prob'].iloc[0]}")
    logging.info(f"test pairwise agreement stats inv: {test_prob['prob_inv'].iloc[0]}")
    logging.info(f"train pairwise agreement stats inv: {train_prob['prob_inv'].iloc[0]}")

    # measuring correlation of ranks on test
    rho, pval = spearmanr(test_final_df["rank"], test_final_df["predicted_rank"])
    rho_train, pval_train = spearmanr(train_scores_df["rank"], train_scores_df["predicted_rank"])
    logging.info(f"Spearman correlation: {rho}, p-value: {pval}, train rho: {rho_train}, train pval: {pval_train}")

    results = {
        "predicted_prob_test": test_prob["prob"].iloc[0],
        "predicted_prob_test_inv": test_prob["prob_inv"].iloc[0],
        "predicted_prob_train": train_prob["prob"].iloc[0],
        "predicted_prob_train_inv": train_prob["prob_inv"].iloc[0],
        "rho_test": rho,
        "rho_abs_test": abs(rho),
        "pval_test": pval,
        "rho_train": rho_train,
        "rho_abs_train": abs(rho_train),
        "pval_train": pval_train,
        "ci_low_test": test_prob["ci_low"].iloc[0],
        "ci_high_test": test_prob["ci_high"].iloc[0],
        "ci_low_inv_test": test_prob["ci_low_inv"].iloc[0],
        "ci_high_inv_test": test_prob["ci_high_inv"].iloc[0],
        "ci_low_train": train_prob["ci_low"].iloc[0],
        "ci_high_train": train_prob["ci_high"].iloc[0],
        "ci_low_inv_train": train_prob["ci_low_inv"].iloc[0],
        "ci_high_inv_train": train_prob["ci_high_inv"].iloc[0],
        "num_train_models": len(pivot_train),
        "num_test_models": len(pivot_test)
    }

    return results

def make_all_pairs_from_ranking(ranks: np.ndarray):
    """
    Build all ordered pairs i j where i is better than j
    """

    idx = np.arange(len(ranks))
    order = np.argsort(ranks)  # ascending, 1 is best
    sorted_idx = idx[order]

    lefts = []
    rights = []
    for p in range(len(sorted_idx)):
        i = sorted_idx[p]
        if p + 1 < len(sorted_idx):
            js = sorted_idx[p + 1 :]
            lefts.append(np.full(js.shape, i, dtype=np.int64))
            rights.append(js.astype(np.int64))

    if not lefts:
        return np.empty((0, 2), dtype=np.int64)
    L = np.concatenate(lefts)
    R = np.concatenate(rights)
    return np.stack([L, R], axis=1)

def batch_iter_pairs(pairs: np.ndarray, batch_size: int, shuffle: bool = True):
    """
    Simple minibatch iterator over pair indices
    pairs[idx, 0] has left indexes of each pair in the batch
    pairs[idx, 1] has the right ones
    """

    n = len(pairs)
    order = np.arange(n)
    if shuffle:
        np.random.shuffle(order)
    for s in range(0, n, batch_size):
        idx = order[s : s + batch_size]
        yield pairs[idx, 0], pairs[idx, 1]

def sublist_to_sparse_vector(full_list, sub_list):
    """
    Obtains a sparse vector with the position of every sub_list item
    present in full_list
    """

    # map each value to its index for fast lookup
    index_map = {col: idx for idx, col in enumerate(full_list)}
    
    # find indices where the sub-list items appear in the full list
    one_indices = sorted(index_map[item] for item in sub_list if item in index_map)
    
    # construct sparse vector: 1.0 in the selected positions
    return SparseVector(len(full_list), {i: 1.0 for i in one_indices})

class RankNetLinearNoBiases(torch.nn.Module):
    """
    Learns weights from pairs
    """
    
    def __init__(self, num_items: int):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(num_items))  # item weights

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X @ self.w

class RankNetLinearBiases(torch.nn.Module):
    """
    Learns weights from pairs
    """
    
    def __init__(self, num_items: int):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(num_items))  # item weights
        self.b = torch.nn.Parameter(torch.zeros(1))  # item biases

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X @ self.w + self.b

class RankNetLinearBiasesSigmoid(torch.nn.Module):
    """
    RankNet with weights constrained to (0, 1)
    """

    def __init__(self, num_items: int, alpha: float = 1.0):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.zeros(num_items))  # unconstrained
        self.b = torch.nn.Parameter(torch.zeros(1))
        self.alpha = alpha  # temperature
        self.register_buffer("w", torch.zeros(num_items))  # not trainable

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.alpha * self.theta)  # (0, 1)
        self.w.copy_(w)
        return X @ w + self.b

class RankNetLinearSoftplus(torch.nn.Module):
    """
    Learns nonnegative weights from pairs
    After training, freezes a single copy of weights in self.w_frozen
    """

    def __init__(self, num_items: int):
        super().__init__()
        self.v = torch.nn.Parameter(torch.zeros(num_items))  # free logits
        self.register_buffer("w", torch.zeros(num_items))  # not trainable
        
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        w = F.softplus(self.v)
        self.w.copy_(w)
        return X @ w

class RankNetLinearSimplex(torch.nn.Module):
    """
    Learns nonnegative (optionally simplex) weights from pairs
    After training, freezes a single copy of weights in self.w_frozen
    """

    def __init__(self, num_items: int, enforce_simplex: bool = True):
        super().__init__()
        self.v = torch.nn.Parameter(torch.zeros(num_items))  # free logits
        self.enforce_simplex = enforce_simplex
        self.register_buffer("w_frozen", None)

    def _current_w(self) -> torch.Tensor:
        # nonnegative via softplus; optionally project to simplex via normalization
        w = F.softplus(self.v)
        if self.enforce_simplex:
            w = w / (w.sum() + 1e-12)
        return w

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        w = self.w_frozen if self.w_frozen is not None else self._current_w()
        return X @ w

class RankNetMLPBiases(nn.Module):
    # two linear layers with relu in between, all unconstrained
    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)   # x @ u + b1
        self.fc2 = nn.Linear(hidden_dim, 1, bias=True)        # h @ v + b2

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(X))   # relu(x @ u + b1)
        s = self.fc2(h)           # h @ v + b2
        return s.squeeze(-1)      # shape (batch,)

class RankNetMLPNoBiases(nn.Module):
    # two linear layers with relu in between, all unconstrained
    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)   # x @ u + b1
        self.fc2 = nn.Linear(hidden_dim, 1, bias=False)     # h @ v + b2

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(X))   # relu(x @ u + b1)
        s = self.fc2(h)           # h @ v + b2
        return s.squeeze(-1)      # shape (batch,)

class RankNetConvexMLPS(torch.nn.Module):
    """
    Two layers with biases; all weights >= 0 and lie on the simplex
    
    layer1: h = relu( X @ U + b1 ),  U >= 0, columns sum to 1, b1 >= 0
    layer2: s = h @ v + b2,          v >= 0, sums to 1,       b2 >= 0
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        # raw parameters (unconstrained)
        self.u_raw  = torch.nn.Parameter(torch.zeros(in_dim, hidden_dim))
        self.v_raw  = torch.nn.Parameter(torch.zeros(hidden_dim))
        self.b1_raw = torch.nn.Parameter(torch.zeros(hidden_dim))
        self.b2_raw = torch.nn.Parameter(torch.zeros(1))

        # frozen copies for inference
        self.register_buffer("u_frozen", None)
        self.register_buffer("v_frozen", None)
        self.register_buffer("b1_frozen", None)
        self.register_buffer("b2_frozen", None)

        # optional approximate effective input weight (not exact with relu+bias)
        self.register_buffer("w", None)

    @staticmethod
    def _simplex_from_logits(t: torch.Tensor, dim: int) -> torch.Tensor:
        # map to nonnegative then normalize to sum 1 along dim
        w = F.softplus(t)
        s = w.sum(dim=dim, keepdim=True) + 1e-12
        return w / s

    @staticmethod
    def _nonneg_from_logits(t: torch.Tensor) -> torch.Tensor:
        # map biases to nonnegative
        return F.softplus(t)

    def _current_params(self):
        # enforce simplex on weights and nonnegativity on biases
        U  = self._simplex_from_logits(self.u_raw, dim=0)   # (in_dim, hidden_dim)
        v  = self._simplex_from_logits(self.v_raw, dim=0)   # (hidden_dim,)
        b1 = self._nonneg_from_logits(self.b1_raw)          # (hidden_dim,)
        b2 = self._nonneg_from_logits(self.b2_raw)          # (1,)
        return U, v, b1, b2

    def freeze_once(self):
        # save single copy for inference and an approximate linear weight
        with torch.no_grad():
            U, v, b1, b2 = self._current_params()
            self.u_frozen  = U.detach().clone()
            self.v_frozen  = v.detach().clone()
            self.b1_frozen = b1.detach().clone()
            self.b2_frozen = b2.detach().clone()
            # approximate effective input weight (exact only if relu identity region)
            self.w = (self.u_frozen @ self.v_frozen).detach().clone()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.u_frozen is not None:
            U, v, b1, b2 = self.u_frozen, self.v_frozen, self.b1_frozen, self.b2_frozen
        else:
            U, v, b1, b2 = self._current_params()

        # layer 1
        h = X @ U + b1
        h = F.relu(h)

        # layer 2
        s = h @ v + b2
        return s.squeeze(-1)

def ndcgLoss1_scheme(G, D, *args):
    return (G / D)[:, :, None]

def ndcgLoss2_scheme(G, D, *args):
    pos_idxs = torch.arange(1, G.shape[1] + 1, device=G.device)
    delta_idxs = torch.abs(pos_idxs[:, None] - pos_idxs[None, :])
    deltas = torch.abs(torch.pow(torch.abs(D[0, delta_idxs - 1]), -1.0) - torch.pow(torch.abs(D[0, delta_idxs]), -1.0))
    deltas.diagonal().zero_()
    return deltas[None, :, :] * torch.abs(G[:, :, None] - G[:, None, :])

def lambdaRank_scheme(G, D, *args):
    return torch.abs(torch.pow(D[:, :, None], -1.0) - torch.pow(D[:, None, :], -1.0)) * torch.abs(G[:, :, None] - G[:, None, :])

def ndcgLoss2PP_scheme(G, D, *args):
    mu = args[0]
    true_sorted_by_preds = args[1]
    return mu * ndcgLoss2_scheme(G, D) + lambdaRank_scheme(G, D)

def rankNet_scheme(G, D, *args):
    return 1.0

def rankNetWeightedByGTDiff_scheme(G, D, *args):
    true_sorted_by_preds = args[1]
    return torch.abs(true_sorted_by_preds[:, :, None] - true_sorted_by_preds[:, None, :])

def rankNetWeightedByGTDiffPowed_scheme(G, D, *args):
    true_sorted_by_preds = args[1]
    return torch.abs(torch.pow(true_sorted_by_preds[:, :, None], 2) - torch.pow(true_sorted_by_preds[:, None, :], 2))

def lambdaLoss(
    y_pred,
    y_true,
    eps=DEFAULT_EPS,
    padded_value_indicator=PADDED_Y_VALUE,
    weighing_scheme=None,
    k=None,
    sigma=1.0,
    mu=10.0,
    reduction="sum",
    reduction_log="binary"):
    """
    LambdaLoss framework for LTR losses implementations
    expects y_pred: [batch_size, slate_length], y_true: [batch_size, slate_length]
    """
    device = y_pred.device
    y_pred = y_pred.clone()
    y_true = y_true.clone()

    if k is None:
        k = y_pred.shape[1]
    k = int(min(k, y_pred.shape[1]))

    padded_mask = y_true == padded_value_indicator
    y_pred[padded_mask] = float("-inf")
    y_true[padded_mask] = float("-inf")

    y_pred_sorted, indices_pred = y_pred.sort(descending=True, dim=-1)
    y_true_sorted, _ = y_true.sort(descending=True, dim=-1)

    true_sorted_by_preds = torch.gather(y_true, dim=1, index=indices_pred)
    true_diffs = true_sorted_by_preds[:, :, None] - true_sorted_by_preds[:, None, :]
    padded_pairs_mask = torch.isfinite(true_diffs)

    if weighing_scheme != "ndcgLoss1_scheme":
        padded_pairs_mask = padded_pairs_mask & (true_diffs > 0)

    ndcg_at_k_mask = torch.zeros((y_pred.shape[1], y_pred.shape[1]), dtype=torch.bool, device=device)
    ndcg_at_k_mask[:k, :k] = 1

    true_sorted_by_preds.clamp_(min=0.0)
    y_true_sorted.clamp_(min=0.0)

    pos_idxs = torch.arange(1, y_pred.shape[1] + 1, device=device)
    D = torch.log2(1.0 + pos_idxs.float())[None, :]
    maxDCGs = torch.sum(((torch.pow(2, y_true_sorted) - 1) / D)[:, :k], dim=-1).clamp(min=eps)
    G = (torch.pow(2, true_sorted_by_preds) - 1) / maxDCGs[:, None]

    if weighing_scheme is None:
        weights = 1.0
    else:
        if weighing_scheme not in globals():
            raise ValueError(f"unknown weighing_scheme: {weighing_scheme}")
        weights = globals()[weighing_scheme](G, D, mu, true_sorted_by_preds)

    scores_diffs = (y_pred_sorted[:, :, None] - y_pred_sorted[:, None, :]).clamp(min=-1e8, max=1e8)
    scores_diffs.masked_fill(torch.isnan(scores_diffs), 0.0)

    weighted_probas = (torch.sigmoid(sigma * scores_diffs).clamp(min=eps) ** weights).clamp(min=eps)

    if reduction_log == "natural":
        losses = torch.log(weighted_probas)
    elif reduction_log == "binary":
        losses = torch.log2(weighted_probas)
    else:
        raise ValueError("reduction_log must be either natural or binary")

    mask = padded_pairs_mask & ndcg_at_k_mask

    if reduction == "sum":
        loss = -torch.sum(losses[mask])
    elif reduction == "mean":
        loss = -torch.mean(losses[mask])
    else:
        raise ValueError("reduction must be either sum or mean")

    return loss

def _ranks_to_relevance_grades(ranks_np, max_grade=20):
    """
    convert dense ranks (1 best) into bounded relevance grades using quantiles
    """

    import numpy as np

    r = np.asarray(ranks_np).astype(np.float64)
    # invert ranks so that lower numerical ranks (better) get higher grades
    r_inverted = -r
    # use quantile-based binning: maps inverted ranks to max_grade evenly distributed grades
    y = np.quantile(r_inverted, np.linspace(0, 1, max_grade + 1), method='lower')
    # assign each inverted rank to its corresponding quantile bin
    grades = np.searchsorted(y, r_inverted, side='right') - 1
    grades = np.clip(grades, 0, int(max_grade))
    return grades.astype(np.int64)

def train_ranknet_lambdaloss(
    pivot_train,
    pivot_test,
    pivot_full,
    model_name_column,
    split_id,
    ranknet_type: str = "linear_biases",
    hidden_dim: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    margin: float = 0.05,
    epochs: int = 100,
    batch_size_pairs: int = 65536,
    device: str = "cuda",
    wandb_dict: dict = None,
    tie_policy: str = "strict",
    # loss selection
    loss_type: str = "lambdaloss",          # "pairwise_ranknet" or "lambdaloss"
    weighing_scheme: str = None,                  # e.g. "lambdaRank_scheme", "rankNet_scheme", "ndcgLoss2_scheme", ...
    k: int = None,                                # ndcg truncation for lambdaloss
    sigma: float = 1.0,                           # lambdaloss sigmoid scale
    mu: float = 10.0,                             # ndcgLoss2PP_scheme weight
    reduction: str = "sum",                       # lambdaloss reduction
    reduction_log: str = "binary",                # lambdaloss log base
    max_relevance_grade: int = 20,                # prevents 2**y overflow
):
    """
    same shape and flow as your original train_ranknet_ltr
    modified parts are only where the loss is computed to support multiple ltr losses
    """

    # tensor conversion
    train_tensor, rank_train, test_tensor, rank_test, full_tensor, rank_full = create_tensors_from_pivotted(
        pivot_train, pivot_test, pivot_full, model_name_column
    )
    X_t = train_tensor
    ranks_t = rank_train
    X_val = test_tensor
    ranks_val = rank_test

    # logging setup for wandb
    wandb_logging = wandb_dict["wandb_logging"]
    if wandb_logging:
        wandb_dict["wandb"].run.name = (
            f"id_{split_id}_ranknet_{ranknet_type}_lr_{str(lr).replace('.', '')}"
            f"_m_{str(margin).replace('.', '')}_wd_{str(weight_decay).replace('.', '')}"
        )

    # training: move data to device
    X_t = X_t.to(device=device, dtype=torch.float32)
    r_t = np.asarray(ranks_t)

    # build training pairs
    pairs = make_all_pairs_from_ranking(r_t)
    num_pairs = len(pairs)
    if num_pairs == 0:
        raise ValueError("not enough models to build training pairs")

    L_np = pairs[:, 0].astype(np.int64)
    R_np = pairs[:, 1].astype(np.int64)
    L_idx = torch.from_numpy(L_np).to(device=device, dtype=torch.long)
    R_idx = torch.from_numpy(R_np).to(device=device, dtype=torch.long)

    # build validation pairs
    if X_val is not None and ranks_val is not None:
        X_val = X_val.to(device=device, dtype=torch.float32)
        r_val = np.asarray(ranks_val)

        val_pairs = make_all_pairs_from_ranking(r_val)
        num_val_pairs = len(val_pairs)
        if num_val_pairs == 0:
            raise ValueError("not enough models to build validation pairs")

        val_L_np = val_pairs[:, 0].astype(np.int64)
        val_R_np = val_pairs[:, 1].astype(np.int64)
        val_L_idx = torch.from_numpy(val_L_np).to(device=device, dtype=torch.long)
        val_R_idx = torch.from_numpy(val_R_np).to(device=device, dtype=torch.long)

    # defining model and optimizer
    if ranknet_type == "linear_nobiases":
        model = RankNetLinearNoBiases(num_items=X_t.shape[1]).to(device)
    elif ranknet_type == "linear_biases":
        model = RankNetLinearBiases(num_items=X_t.shape[1]).to(device)
    elif ranknet_type == "linear_biases_sigmoid":
        model = RankNetLinearBiasesSigmoid(num_items=X_t.shape[1], alpha=1.0).to(device)
    elif ranknet_type == "linear_softplus":
        model = RankNetLinearSoftplus(num_items=X_t.shape[1]).to(device)
    elif ranknet_type == "linear_simplex":
        model = RankNetLinearSimplex(num_items=X_t.shape[1], enforce_simplex=True).to(device)
    elif ranknet_type == "mlp_nobiases":
        model = RankNetMLPNoBiases(in_dim=X_t.shape[1], hidden_dim=hidden_dim).to(device)
    elif ranknet_type == "mlp_biases":
        model = RankNetMLPBiases(in_dim=X_t.shape[1], hidden_dim=hidden_dim).to(device)
    elif ranknet_type == "mlp_simplex":
        model = RankNetConvexMLPS(in_dim=X_t.shape[1], hidden_dim=hidden_dim).to(device)
    else:
        raise ValueError(f"unknown ranknet_type: {ranknet_type}")

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    softplus = torch.nn.Softplus(beta=1.0)

    # lambdaloss targets (single slate) setup
    # only used when loss_type == "lambdaloss"
    if loss_type == "lambdaloss":
        y_train = _ranks_to_relevance_grades(r_t, max_grade=max_relevance_grade)
        y_train_t = torch.from_numpy(y_train).to(device=device, dtype=torch.float32).view(1, -1)

        if X_val is not None and ranks_val is not None:
            y_val = _ranks_to_relevance_grades(r_val, max_grade=max_relevance_grade)
            y_val_t = torch.from_numpy(y_val).to(device=device, dtype=torch.float32).view(1, -1)

    # track best epoch by average pairwise loss
    best_loss = float("inf")
    best_state = None

    for ep in tqdm(range(epochs)):
        model.train()

        total = 0.0
        count = 0
        train_loss = None
        val_loss = None
        current_preds = None

        if loss_type == "pairwise_ranknet":
            perm = torch.randperm(num_pairs, device=device)
            L_shuf = L_idx[perm]
            R_shuf = R_idx[perm]

            for start in range(0, num_pairs, batch_size_pairs):
                end = start + batch_size_pairs
                L_batch = L_shuf[start:end]
                R_batch = R_shuf[start:end]

                sL = model(X_t[L_batch])
                sR = model(X_t[R_batch])
                delta = sL - sR

                # pairwise logistic loss with margin
                loss = softplus(-(delta - margin)).mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                batch_size = L_batch.shape[0]
                total += float(loss.detach().cpu()) * batch_size
                count += batch_size

        elif loss_type == "lambdaloss":
            # lambdaloss training
            # compute listwise loss on a single slate [1, N] using the chosen weighing_scheme
            y_pred = model(X_t).view(1, -1)

            loss = lambdaLoss(
                y_pred=y_pred,
                y_true=y_train_t,
                eps=DEFAULT_EPS,
                padded_value_indicator=PADDED_Y_VALUE,
                weighing_scheme=weighing_scheme,
                k=(y_pred.shape[1] if k is None else k),
                sigma=sigma,
                mu=mu,
                reduction=reduction,
                reduction_log=reduction_log,
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total += float(loss.detach().cpu())
            count += 1

        else:
            raise ValueError(f"unknown loss_type: {loss_type}")

        train_loss = total / max(1, count)

        # validation loss
        if X_val is not None and ranks_val is not None:
            model.eval()
            with torch.no_grad():
                if loss_type == "pairwise_ranknet":
                    val_total = 0.0
                    val_count = 0

                    for start in range(0, num_val_pairs, batch_size_pairs):
                        end = start + batch_size_pairs
                        Lb = val_L_idx[start:end]
                        Rb = val_R_idx[start:end]

                        sL = model(X_val[Lb])
                        sR = model(X_val[Rb])
                        delta_val = sL - sR

                        vloss = softplus(-(delta_val - margin)).mean()

                        bs = int(Lb.shape[0])
                        val_total += float(vloss.detach().cpu()) * bs
                        val_count += bs

                    val_loss = val_total / max(1, val_count)

                elif loss_type == "lambdaloss":
                    y_pred_val = model(X_val).view(1, -1)

                    vloss = lambdaLoss(
                        y_pred=y_pred_val,
                        y_true=y_val_t,
                        eps=DEFAULT_EPS,
                        padded_value_indicator=PADDED_Y_VALUE,
                        weighing_scheme=weighing_scheme,
                        k=(y_pred_val.shape[1] if k is None else k),
                        sigma=sigma,
                        mu=mu,
                        reduction=reduction,
                        reduction_log=reduction_log,
                    )

                    val_loss = float(vloss.detach().cpu())

            current_preds = evaluate_rank_predictions(
                model, model_name_column, X_t, X_val, pivot_train, pivot_test, tie_policy=tie_policy
            )

        # logging
        payload = {
            "train_loss": train_loss,
            "val_loss": val_loss,
        }

        if current_preds is not None:
            payload.update(
                {
                    "predicted_prob_test": current_preds["predicted_prob_test"],
                    "predicted_prob_test_inv": current_preds["predicted_prob_test_inv"],
                    "predicted_prob_train": current_preds["predicted_prob_train"],
                    "predicted_prob_train_inv": current_preds["predicted_prob_train_inv"],
                    "rho_test": current_preds["rho_test"],
                    "rho_abs_test": abs(current_preds["rho_test"]),
                    "pval_test": current_preds["pval_test"],
                    "rho_train": current_preds["rho_train"],
                    "rho_abs_train": abs(current_preds["rho_train"]),
                    "pval_train": current_preds["pval_train"],
                }
            )

        logging.info(str(payload))

        if wandb_logging:
            wandb.log(payload)

    if wandb_logging:
        wandb_dict["wandb"].finish()
    return model

#### pipeline functions ####

def ltr_pipeline(config):
    """
    LTR pipeline 
    - Uses all models specified on input json for training and eval
    - Obtains metrics for every split and logs them in wandb if specified
    - Stores final results in evaluation folder
    """
    
    # loading config params
    preprocessing_path = config.preprocessing_path 
    base_inputs_path = config.base_inputs_path
    experiment_benchmarks_path = config.experiment_benchmarks_path
    custom_target = config.custom_target
    seed = config.random_seed    
    ranknet_type = config.ranknet_type # "linear_nobiases", "linear_biases", "linear_nonnegative", "linear_simplex", "mlp_nobiases", "mlp_biases", "mlp_simplex"
    epochs = config.epochs
    model_name_column = config.model_name_column
    wandb_logging = config.wandb_logging # true or false
    use_cval = config.use_cval # true or false
    if config.add_experiment_prefix:
        experiment_prefix = config.experiment_prefix

    # split parameters
    use_custom_split = config.use_custom_split
    if use_custom_split:
        custom_split_folder_path = config.custom_split_folder_path
        custom_split_file_name = config.custom_split_file_name
        custom_split_path = os.path.join(custom_split_folder_path, custom_split_file_name)
    
    cleaning_protocol = config.cleaning_protocol
    if cleaning_protocol == "no_cleaning":
        suffix = "nc"
    else:
        raise ValueError(f"unknown cleaning_protocol: {cleaning_protocol}")
    
    logging.info(f"pipeline settings str: {cleaning_protocol}")

    # holdout parameters
    if config.type_of_holdout == "percent":
        holdout_str = f"p{str(config.holdout_percent).replace('0.', '')}"
    elif config.type_of_holdout == "top_k":
        holdout_str = f"k{str(config.holdout_top_k).replace('0.', '')}"
    elif config.type_of_holdout == "custom":
        holdout_str = config.type_of_holdout

    # loading benchmarks file
    with open(experiment_benchmarks_path) as file:
        benchs_json = json.load(file)
        candidate_benchmarks = benchs_json["candidate_benchmarks"]
        target_name = benchs_json["target_benchmark"]
    
    # loading updated benchmark names dict
    with open(os.path.join(base_inputs_path, "updated_benchmark_names.json")) as file:
        updated_benchmark_names = json.load(file)

    # updating benchmark names    
    if custom_target:
        updated_target_name = target_name
        target_column = updated_target_name
    else:
        updated_target_name = updated_benchmark_names[target_name]
        target_column = updated_target_name + "_percentage_correct"
    
    logging.info(f"current target: {target_name}, updated target name: {updated_target_name}, model: {ranknet_type}, holdout: {holdout_str}")

    # wandb project name
    wandb_dict = {"wandb_logging": wandb_logging, "wandb": None}
    if wandb_logging:
        wandb_project_name = config.wandb_project_name
        wandb.init(
            project=wandb_project_name,
            config=OmegaConf.to_container(config, resolve=True),
            mode="online"
        )
        wandb_dict["wandb"] = wandb
        logging.info(f"initialized wandb project: {wandb_project_name}")

    # setting up paths
    if config.add_experiment_prefix:
        current_experiment_path = os.path.join(preprocessing_path, experiment_prefix + target_name)
    else:
        current_experiment_path = os.path.join(preprocessing_path, target_name)
    evaluation_path = os.path.join(current_experiment_path, f"evaluation_{suffix}_ltr")
    os.makedirs(evaluation_path, exist_ok=True)

    # setting up cv subsampling paths
    features_path = os.path.join(current_experiment_path, f"features_{suffix}")

    set_seed(seed)
        
    # loading features
    with open(os.path.join(features_path, "full_q_level.pkl"), "rb") as file:
        pivot_full = pkl.load(file)
    
    logging.info("loaded pivoted dataframes successfully")
    
    if use_custom_split:
        # NOTE: no need to append train and val sets since we will obtain train from custom split
        # obtaining pivot train and test based on custom split
        with open(custom_split_path, "r") as file:
            custom_split = json.load(file)
        
        # loading custom split parameters
        custom_train_models = custom_split["train_models"]
        custom_test_models = custom_split["test_models"]
        split_id = custom_split["split_id"]
        custom_split_highest_rank = custom_split["highest_rank"]
        custom_split_lowest_rank = custom_split["lowest_rank"]

        # dropping duplicates in terms of model name
        pivot_full.drop_duplicates(subset=[model_name_column], inplace=True)

        logging.info(f"pivot full set size:: {pivot_full.shape[0]}, loaded custom split from {custom_split_path}, split_id: {split_id}, num train models: {len(custom_train_models)}, num test models: {len(custom_test_models)}")

        # filtering to custom train and test models
        pivot_train = pivot_full[pivot_full[model_name_column].isin(custom_train_models)]
        pivot_test = pivot_full[pivot_full[model_name_column].isin(custom_test_models)]

        logging.info(f"filtered pivoted dataframes to custom split, train set size: {pivot_train.shape}, test set size: {pivot_test.shape[0]}, split_id: {split_id} (highest rank: {custom_split_highest_rank}, lowest rank: {custom_split_lowest_rank})")

    else:
        # concatenating default train and val sets
        split_id = "default"
        pivot_train = pd.concat([pivot_train, pivot_val], ignore_index=True)
        logging.info(f"concatenated train and val sets for training, new train set size: {pivot_train.shape[0]}")

    if config.use_custom_qs_path:
        current_qs_path = os.path.join(config.custom_qs_path, config.custom_qs_file_name)

        # loading custom questions from file
        with open(current_qs_path, "r") as file:
            sampled_questions_dict = json.load(file)
        
        sampled_questions = sampled_questions_dict["questions"]
        subsplit_id = sampled_questions_dict["subsplit_id"]

        pivot_train = pivot_train[[model_name_column, "rank"] + sampled_questions]
        pivot_test = pivot_test[[model_name_column, "rank"] + sampled_questions]
        pivot_full = pivot_full[[model_name_column, "rank"] + sampled_questions]

        split_id += "_" + subsplit_id
        logging.info(f"filtered pivoted dataframes to best sampled questions from custom path, num questions: {len(sampled_questions)}")

    else:
        logging.info(f"not using cval best sampled questions, using all questions available, length of questions: {len(pivot_train.columns)-2}")

    # sorting pivot dfs by rank
    pivot_train = pivot_train.sort_values(by="rank", ascending=True).reset_index(drop=True)
    pivot_test = pivot_test.sort_values(by="rank", ascending=True).reset_index(drop=True)
    pivot_full = pivot_full.sort_values(by="rank", ascending=True).reset_index(drop=True) 

    if config.use_custom_test_rank:
        # loading custom test ranks from file
        custom_test_ranks_df = pd.read_excel(config.custom_test_rank_path)
        pivot_test = pivot_test.drop(columns=["rank"])
        pivot_test = pivot_test.merge(custom_test_ranks_df[[model_name_column, "rank"]], on=model_name_column, how="left")
        logging.info(f"loaded custom test ranks from {config.custom_test_rank_path}")

    models_folder_name = "models"
    ranks_folder_name = "ranks"
    results_folder_name = "results"
    if config.validation_run: 
        models_folder_name += "_val"
        ranks_folder_name += "_val"
        results_folder_name += "_val"
    
    if config.run_ranknet: # final evaluation on test set using ranknet
    
        # hyperparameters
        lr = config.lr 
        margin = config.margin
        weight_decay = config.weight_decay
        hyperparams_str = f"lr_{str(lr).replace('.', '')}_m_{str(margin).replace('.', '')}_wd_{str(weight_decay).replace('.', '')}"
        logging.info(f"using ranknet hyperparameters: {hyperparams_str}, ranknet_type: {ranknet_type}")

        # if config.use_lambdaloss:
        model_name = f"lambdaloss_sch_{config.lambdaloss_scheme}_rel_{config.max_relevance_grade}_{holdout_str}_{ranknet_type}_s{split_id}-pars-{hyperparams_str}.pkl"

        os.makedirs(os.path.join(evaluation_path, models_folder_name), exist_ok=True)

        if not os.path.exists(os.path.join(evaluation_path, models_folder_name, model_name)): 
            # training model on full training set w/ best hyperparams
            open_llm_model = train_ranknet_lambdaloss(pivot_train, pivot_test, pivot_full, model_name_column, split_id, lr=lr, margin=margin,
                                            weight_decay=weight_decay, ranknet_type=ranknet_type, epochs=epochs, wandb_dict=wandb_dict,
                                            weighing_scheme=config.lambdaloss_scheme, max_relevance_grade=config.max_relevance_grade)
            torch.save(open_llm_model, os.path.join(evaluation_path, models_folder_name, model_name))
        else:
            open_llm_model = torch.load(os.path.join(evaluation_path, models_folder_name, model_name))
            open_llm_model.eval()
        
        train_tensor, rank_train, test_tensor, rank_test, full_tensor, rank_full = create_tensors_from_pivotted(pivot_train, pivot_test, pivot_full, model_name_column)

        # evaluating model
        scores_test_sampling_only = test_tensor @ torch.ones(test_tensor.shape[1])
        scores_test = open_llm_model(test_tensor.to(device="cuda", dtype=torch.float32)).detach().cpu().numpy()
        
        # evaluating on full data (train + test)
        scores_full_sampling_only = full_tensor @ torch.ones(full_tensor.shape[1])
        scores_full = open_llm_model(full_tensor.to(device="cuda", dtype=torch.float32)).detach().cpu().numpy()

        # adding predicted rank to test dataset
        test_final_df = pivot_test[[model_name_column, "rank"]]
        test_final_df["predicted_scores"] = scores_test
        test_final_df["predicted_scores_sampling_only"] = scores_test_sampling_only
        test_final_df["predicted_rank"] = test_final_df["predicted_scores"].rank(method="dense", ascending=False).astype(int)
        test_final_df["predicted_rank_sampling_only"] = test_final_df["predicted_scores_sampling_only"].rank(method="dense", ascending=False).astype(int)

        # obtaining prob of correctly ranking model
        test_prob_half = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy="half")
        test_prob_drop = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy="drop")
        test_prob_strict = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy="strict")
        logging.info(f"test pairwise agreement stats: {test_prob_half['prob'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (drop ties): {test_prob_drop['prob'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (strict): {test_prob_strict['prob'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (inverted): {test_prob_half['prob_inv'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (drop ties, inverted): {test_prob_drop['prob_inv'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (strict, inverted): {test_prob_strict['prob_inv'].iloc[0]}")

        # adding predicted rank to full dataset
        full_final_df = pivot_full[[model_name_column, "rank"]]
        full_final_df["predicted_scores"] = scores_full
        full_final_df["predicted_scores_sampling_only"] = scores_full_sampling_only
        full_final_df["predicted_rank"] = full_final_df["predicted_scores"].rank(method="dense", ascending=False).astype(int)
        full_final_df["predicted_rank_sampling_only"] = full_final_df["predicted_scores_sampling_only"].rank(method="dense", ascending=False).astype(int)

        # measuring correlation of ranks on test
        rho, pval = spearmanr(test_final_df["rank"], test_final_df["predicted_rank"])
        rho_ci_lower, rho_ci_upper = obtain_ci_spearmanr(rho, len(test_final_df))

        # logging.info(f"test_final_df: {test_final_df}")
        rho_sampling_only, pval_sampling_only = spearmanr(test_final_df["rank"], test_final_df["predicted_rank_sampling_only"])
        logging.info(f"Spearman correlation: {rho}")
        logging.info(f"p-value: {pval}")
        logging.info(f"Spearman correlation (sampling only): {rho_sampling_only}")
        logging.info(f"p-value (sampling only): {pval_sampling_only}")

        os.makedirs(os.path.join(evaluation_path, results_folder_name), exist_ok=True)
        final_results_path = os.path.join(evaluation_path, results_folder_name, f"final_results_{holdout_str}_lambdaloss_{config.lambdaloss_scheme}_{ranknet_type}_rel_{config.max_relevance_grade}_split_{split_id}-pars-{hyperparams_str}.xlsx")
        # if config.use_lambdarank:
        #     final_results_path = os.path.join(evaluation_path, results_folder_name, f"final_results_{holdout_str}_lambdarank_{ranknet_type}_split_{split_id}-pars-{hyperparams_str}.xlsx")
        # else:
        #     final_results_path = os.path.join(evaluation_path, results_folder_name, f"final_results_{holdout_str}_{ranknet_type}_split_{split_id}-pars-{hyperparams_str}.xlsx")
            
        final_results = {
            "predicted_prob_half": test_prob_half["prob"].iloc[0],
            "predicted_prob_drop": test_prob_drop["prob"].iloc[0],
            "predicted_prob_strict": test_prob_strict["prob"].iloc[0],
            "predicted_prob_half_inv": test_prob_half["prob_inv"].iloc[0],
            "predicted_prob_drop_inv": test_prob_drop["prob_inv"].iloc[0],
            "predicted_prob_strict_inv": test_prob_strict["prob_inv"].iloc[0],
            "predicted_prob_strict_lower": test_prob_strict["ci_low"].iloc[0],
            "predicted_prob_strict_upper": test_prob_strict["ci_high"].iloc[0],
            "predicted_prob_strict_lower_inv": test_prob_strict["ci_low_inv"].iloc[0],
            "predicted_prob_strict_upper_inv": test_prob_strict["ci_high_inv"].iloc[0],
            "rho": rho,
            "rho_ci_lower": rho_ci_lower,
            "rho_ci_upper": rho_ci_upper,
            "rho_abs": abs(rho),
            "pval": pval,
            "rho_sampling_only": rho_sampling_only,
            "rho_abs_sampling_only": abs(rho_sampling_only),
            "pval_sampling_only": pval_sampling_only,
            "num_train_models": len(pivot_train),
            "num_test_models": len(pivot_test),
            "ranknet_type": ranknet_type,
            "target_benchmark": target_name,
            "holdout_str": holdout_str,
            "split_id": split_id,
            "highest_rank": custom_split_highest_rank if use_custom_split else None,
            "lowest_rank": custom_split_lowest_rank if use_custom_split else None
        }

        # storing final results
        final_results = pd.DataFrame([final_results])
        final_results.to_excel(final_results_path, index=False)
        os.makedirs(os.path.join(evaluation_path, ranks_folder_name), exist_ok=True)
        test_final_df.to_excel(os.path.join(evaluation_path, ranks_folder_name, f"test_final_df_{holdout_str}_lambdaloss_{config.lambdaloss_scheme}_{ranknet_type}_rel_{config.max_relevance_grade}_split_{split_id}-pars-{hyperparams_str}.xlsx"), index=False)
        full_final_df.to_excel(os.path.join(evaluation_path, ranks_folder_name, f"full_final_df_{holdout_str}_lambdaloss_{config.lambdaloss_scheme}_{ranknet_type}_rel_{config.max_relevance_grade}_split_{split_id}-pars-{hyperparams_str}.xlsx"), index=False)

        logging.info(f"stored final results at: {final_results_path}")
        return final_results, test_final_df, full_final_df
    
    elif config.run_random: # obtain ranks without ranknet

        set_seed(seed_from_string(target_name)) # setting seed based on target name for different seeds across targets

        # choosing random candidate benchmark
        random_candidate_benchmark = np.random.choice(candidate_benchmarks, 1)[0]
        logging.info(f"randomly chosen candidate benchmark: {random_candidate_benchmark}")
        if "mmlu_pro" in random_candidate_benchmark:
            random_candidate_benchmark = "mmlu_pro_" + random_candidate_benchmark.replace("_mmlu_pro", "")
            logging.info(f"updated random candidate benchmark name: {random_candidate_benchmark}")

        # simple ranking based on summed scores across questions for all splits
        # cols_to_sum = [col for col in pivot_test.columns if col not in [model_name_column, "rank"]]

        # obtaining columns for chosen candidate benchmark
        logging.info(f"len all columns in pivot_test: {len(pivot_test.columns.tolist())}")
        cols_to_sum = [col for col in pivot_test.columns if random_candidate_benchmark in col]
        chosen_candidate_cols = [model_name_column, "rank"] + cols_to_sum
        logging.info(f"num columns chosen for candidate benchmark {random_candidate_benchmark}: {len(cols_to_sum)}")
        
        pivot_test["accuracy_score"] = pivot_test[cols_to_sum].sum(axis=1)
        pivot_full["accuracy_score"] = pivot_full[cols_to_sum].sum(axis=1)
        logging.info(f"shape pivot_test: {pivot_test.shape}, shape pivot_full: {pivot_full.shape}")

        test_final_df = pivot_test[[model_name_column, "accuracy_score", "rank"]]
        full_final_df = pivot_full[[model_name_column, "accuracy_score", "rank"]]

        test_final_df["predicted_rank"] = test_final_df["accuracy_score"].rank(method="dense", ascending=False).astype(int)
        full_final_df["predicted_rank"] = full_final_df["accuracy_score"].rank(method="dense", ascending=False).astype(int)

        # obtaining prob of correctly ranking model
        test_prob_half = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy="half")
        test_prob_drop = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy="drop")
        test_prob_strict = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy="strict")
        logging.info(f"test pairwise agreement stats: {test_prob_half['prob'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (drop ties): {test_prob_drop['prob'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (strict): {test_prob_strict['prob'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (inverted): {test_prob_half['prob_inv'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (drop ties, inverted): {test_prob_drop['prob_inv'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (strict, inverted): {test_prob_strict['prob_inv'].iloc[0]}")
        
        # measuring correlation of ranks on test
        rho, pval = spearmanr(test_final_df["rank"], test_final_df["predicted_rank"])
        rho_ci_lower, rho_ci_upper = obtain_ci_spearmanr(rho, len(test_final_df))
        logging.info(f"Spearman correlation: {rho}")
        logging.info(f"p-value: {pval}")

        os.makedirs(os.path.join(evaluation_path, "results_rand"), exist_ok=True)
        final_results_path = os.path.join(evaluation_path, "results_rand", f"final_results_{holdout_str}_random_bmark_split_{split_id}.xlsx")
        final_results = {
            "predicted_prob_half": test_prob_half["prob"].iloc[0],
            "predicted_prob_drop": test_prob_drop["prob"].iloc[0],
            "predicted_prob_strict": test_prob_strict["prob"].iloc[0],
            "predicted_prob_half_inv": test_prob_half["prob_inv"].iloc[0],
            "predicted_prob_drop_inv": test_prob_drop["prob_inv"].iloc[0],
            "predicted_prob_strict_inv": test_prob_strict["prob_inv"].iloc[0],
            "predicted_prob_strict_lower": test_prob_strict["ci_low"].iloc[0],
            "predicted_prob_strict_upper": test_prob_strict["ci_high"].iloc[0],
            "predicted_prob_strict_lower_inv": test_prob_strict["ci_low_inv"].iloc[0],
            "predicted_prob_strict_upper_inv": test_prob_strict["ci_high_inv"].iloc[0],
            "rho": rho,
            "rho_ci_lower": rho_ci_lower,
            "rho_ci_upper": rho_ci_upper,
            "rho_abs": abs(rho),
            "pval": pval,
            "num_train_models": len(pivot_train),
            "num_test_models": len(pivot_test),
            "ranknet_type": ranknet_type,
            "target_benchmark": target_name,
            "holdout_str": holdout_str,
            "split_id": split_id,
            "highest_rank": custom_split_highest_rank if use_custom_split else None,
            "lowest_rank": custom_split_lowest_rank if use_custom_split else None,
            "chosen_benchmark": random_candidate_benchmark
        }

        # storing final results
        final_results = pd.DataFrame([final_results])
        final_results.to_excel(final_results_path, index=False)
        os.makedirs(os.path.join(evaluation_path, "ranks_rand"), exist_ok=True)
        test_final_df.to_excel(os.path.join(evaluation_path, "ranks_rand", f"test_final_df_{holdout_str}_random_bmark_split_{split_id}.xlsx"), index=False)
        full_final_df.to_excel(os.path.join(evaluation_path, "ranks_rand", f"full_final_df_{holdout_str}_random_bmark_split_{split_id}.xlsx"), index=False)

        return final_results, test_final_df, full_final_df
    
    elif config.run_ablation:
        
        # using all candidate benchmarks
        # simple ranking based on summed scores across questions for all splits
        # cols_to_sum = [col for col in pivot_test.columns if col not in [model_name_column, "rank"]]

        # obtaining columns for chosen candidate benchmark
        logging.info(f"len all columns in pivot_test: {len(pivot_test.columns.tolist())}")
        cols_to_sum = [col for col in pivot_test.columns if col not in [model_name_column, "rank"]]
        chosen_candidate_cols = [model_name_column, "rank"] + cols_to_sum
        
        pivot_test["accuracy_score"] = pivot_test[cols_to_sum].sum(axis=1)
        pivot_full["accuracy_score"] = pivot_full[cols_to_sum].sum(axis=1)
        logging.info(f"shape pivot_test: {pivot_test.shape}, shape pivot_full: {pivot_full.shape}")

        test_final_df = pivot_test[[model_name_column, "accuracy_score", "rank"]]
        full_final_df = pivot_full[[model_name_column, "accuracy_score", "rank"]]

        test_final_df["predicted_rank"] = test_final_df["accuracy_score"].rank(method="dense", ascending=False).astype(int)
        full_final_df["predicted_rank"] = full_final_df["accuracy_score"].rank(method="dense", ascending=False).astype(int)

        # obtaining prob of correctly ranking model
        test_prob_half = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy="half")
        test_prob_drop = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy="drop")
        test_prob_strict = pairwise_agreement_stats(test_final_df, "rank", "predicted_rank", tie_policy="strict")
        logging.info(f"test pairwise agreement stats: {test_prob_half['prob'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (drop ties): {test_prob_drop['prob'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (strict): {test_prob_strict['prob'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (inverted): {test_prob_half['prob_inv'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (drop ties, inverted): {test_prob_drop['prob_inv'].iloc[0]}")
        logging.info(f"test pairwise agreement stats (strict, inverted): {test_prob_strict['prob_inv'].iloc[0]}")
        
        # measuring correlation of ranks on test
        rho, pval = spearmanr(test_final_df["rank"], test_final_df["predicted_rank"])
        rho_ci_lower, rho_ci_upper = obtain_ci_spearmanr(rho, len(test_final_df))
        logging.info(f"Spearman correlation: {rho}")
        logging.info(f"p-value: {pval}")

        os.makedirs(os.path.join(evaluation_path, "results_ablation"), exist_ok=True)
        final_results_path = os.path.join(evaluation_path, "results_ablation", f"final_results_{holdout_str}_ablation_split_{split_id}.xlsx")
        final_results = {
            "predicted_prob_half": test_prob_half["prob"].iloc[0],
            "predicted_prob_drop": test_prob_drop["prob"].iloc[0],
            "predicted_prob_strict": test_prob_strict["prob"].iloc[0],
            "predicted_prob_half_inv": test_prob_half["prob_inv"].iloc[0],
            "predicted_prob_drop_inv": test_prob_drop["prob_inv"].iloc[0],
            "predicted_prob_strict_inv": test_prob_strict["prob_inv"].iloc[0],
            "predicted_prob_strict_lower": test_prob_strict["ci_low"].iloc[0],
            "predicted_prob_strict_upper": test_prob_strict["ci_high"].iloc[0],
            "predicted_prob_strict_lower_inv": test_prob_strict["ci_low_inv"].iloc[0],
            "predicted_prob_strict_upper_inv": test_prob_strict["ci_high_inv"].iloc[0],
            "rho": rho,
            "rho_ci_lower": rho_ci_lower,
            "rho_ci_upper": rho_ci_upper,
            "rho_abs": abs(rho),
            "pval": pval,
            "num_train_models": len(pivot_train),
            "num_test_models": len(pivot_test),
            "ranknet_type": ranknet_type,
            "target_benchmark": target_name,
            "holdout_str": holdout_str,
            "split_id": split_id,
            "highest_rank": custom_split_highest_rank if use_custom_split else None,
            "lowest_rank": custom_split_lowest_rank if use_custom_split else None,
            "chosen_benchmark": "all"
        }

        # storing final results
        final_results = pd.DataFrame([final_results])
        final_results.to_excel(final_results_path, index=False)
        os.makedirs(os.path.join(evaluation_path, "ranks_ablation"), exist_ok=True)
        test_final_df.to_excel(os.path.join(evaluation_path, "ranks_ablation", f"test_final_df_{holdout_str}_ablation_split_{split_id}.xlsx"), index=False)
        full_final_df.to_excel(os.path.join(evaluation_path, "ranks_ablation", f"full_final_df_{holdout_str}_ablation_split_{split_id}.xlsx"), index=False)

        return final_results, test_final_df, full_final_df

if __name__ == "__main__":
    print("Functions for Learning-to-Rank pipeline")
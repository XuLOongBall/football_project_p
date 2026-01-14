import numpy as np
from scipy.stats import poisson


def estimate_lambda(history_goals):
    """
    使用历史比赛的总进球数估计泊松分布参数 λ

    Parameters
    ----------
    history_goals : array-like
        历史比赛的总进球数（例如 [2,1,3,0,...]）

    Returns
    -------
    float
        泊松分布的均值参数 λ
    """
    history_goals = np.asarray(history_goals)

    if len(history_goals) == 0:
        raise ValueError("history_goals is empty")

    return history_goals.mean()


def predict_goal_distribution(history_goals, max_goal=7):
    """
    根据历史数据预测下一场比赛的总进球概率分布

    P(G=k) for k=0..6
    P(G>=7) 合并为一类

    Parameters
    ----------
    history_goals : array-like
        当前比赛之前的历史总进球
    max_goal : int
        最大进球数类别（默认 7，表示 >=7）

    Returns
    -------
    probs : dict
        {0: p0, 1: p1, ..., 7: p7}
    """
    lam = estimate_lambda(history_goals)

    probs = {}

    # 0~6 球
    for k in range(max_goal):
        probs[k] = poisson.pmf(k, lam)

    # >=7 球
    probs[max_goal] = 1.0 - sum(probs.values())

    return probs


def odds_implied_distribution(odds, max_goal: int = 7):
    """
    用庄家赔率反推“隐含概率”，并做归一化（消除水位/返还率影响）。

    约定：
    - odds[k] 表示“总进球=k”的赔率（k=0..6）
    - odds[7] 表示“总进球>=7”的赔率（在清洗阶段已把>=7合并为7）

    重要：实际数据里可能出现缺失/NaN/非正赔率。遇到这些值时，
    我们把该项隐含概率视为 0，并在最后重新归一化；若全部为 0，
    则退化为均匀分布。
    """
    inv = {}
    for k in range(max_goal + 1):
        v = odds.get(k, None) if isinstance(odds, dict) else None
        try:
            v = float(v)
        except Exception:
            v = float("nan")

        if (not np.isfinite(v)) or v <= 0:
            inv[k] = 0.0
        else:
            inv[k] = 1.0 / v

    s = float(sum(inv.values()))
    if (not np.isfinite(s)) or s <= 0:
        # 极端情况：全部无效，退化为均匀分布
        return {k: 1.0 / (max_goal + 1) for k in range(max_goal + 1)}

    return {k: inv[k] / s for k in range(max_goal + 1)}


def blend_poisson_and_odds(poisson_dist, odds, weight_poisson: float = 0.5, max_goal: int = 7):
    """
    融合两种概率（权重默认各 50%）：
    final = w * P_poisson + (1-w) * P_odds

    返回 dict: {0: p0, ..., 7: p7}
    """
    w = float(weight_poisson)
    w = 0.0 if w < 0 else (1.0 if w > 1 else w)

    odds_dist = odds_implied_distribution(odds, max_goal=max_goal)

    out = {}
    for k in range(max_goal + 1):
        p1 = float(poisson_dist.get(k, 0.0))
        p2 = float(odds_dist.get(k, 0.0))
        out[k] = w * p1 + (1.0 - w) * p2

    # 归一化一次，避免数值误差
    s = sum(out.values())
    if s > 0:
        out = {k: out[k] / s for k in out}
    return out

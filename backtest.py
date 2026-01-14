import pandas as pd

import config
from model.poisson_model import predict_goal_distribution, blend_poisson_and_odds
from selection import select_matches_for_month
from betting import settle_bet


def run_backtest(df: pd.DataFrame, scheme: str = "P"):
    """
    主回测流程：按月选场 + 按时间下注
    scheme="EV" -> 方案A（按EV排序选场）
    scheme="P"  -> 方案B（按p_S排序选场）
    """
    results = []

    martingale_level = 0
    bankroll = 0.0

    df = df.sort_values("date").reset_index(drop=True)

    for month, df_month in df.groupby("month_id"):
        df_history = df[df["date"] < df_month["date"].min()]
        # 排除无效比赛，避免污染历史窗口
        if "is_void" in df_history.columns:
            df_history = df_history[pd.to_numeric(df_history["is_void"], errors="coerce").fillna(0).astype(int) == 0]


        if len(df_history) < config.ROLLING_WINDOW:
            continue

        month_matches = []
        history_goals = pd.to_numeric(df_history["total_goals"], errors="coerce").dropna().astype(int).values[-config.ROLLING_WINDOW:]

        for _, row in df_month.iterrows():
            poisson_dist = predict_goal_distribution(history_goals)
            # ✅ 新规则：泊松概率 与 赔率隐含概率 各 50% 融合
            prob_dist = blend_poisson_and_odds(poisson_dist, row["odds"], weight_poisson=0.5)

            match_record = {
                "date": row["date"],
                "month_id": row["month_id"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "y_true": row["total_goals"],
                "odds": row["odds"],
                "prob_dist": prob_dist
            }
            month_matches.append(match_record)

        # ✅ 这里：把 scheme 传进去
        selected_matches = select_matches_for_month(
            month_matches,
            min_bets=config.MONTHLY_MIN_BETS,
            scheme=scheme
        )
        if not selected_matches:
            continue

        selected_matches.sort(key=lambda x: x["date"])

        for match in selected_matches:
            settle = settle_bet(
                selected_set=match["selected_set"],
                odds=match["odds"],
                y_true=match["y_true"],
                level=martingale_level
            )

            martingale_level = settle["next_level"]
            bankroll += settle["profit"]

            result = {
                "date": match["date"],
                "month_id": match["month_id"],
                "scheme": scheme,                         # ✅ 新增
                "ev_fallback": match.get("ev_fallback", 0),# ✅ 新增
                "home_team": match["home_team"],
                "away_team": match["away_team"],
                "y_true": match["y_true"],
                "selected_set": match["selected_set"],
                "p_selected": match["p_selected"],
                "p0": float(match["prob_dist"].get(0, 0.0)),
                "p1": float(match["prob_dist"].get(1, 0.0)),
                "p2": float(match["prob_dist"].get(2, 0.0)),
                "p3": float(match["prob_dist"].get(3, 0.0)),
                "p4": float(match["prob_dist"].get(4, 0.0)),
                "p5": float(match["prob_dist"].get(5, 0.0)),
                "p6": float(match["prob_dist"].get(6, 0.0)),
                "p7": float(match["prob_dist"].get(7, 0.0)),
                "is_void": int(settle.get("is_void", match.get("is_void", 0))),
                "ev_selected": match.get("ev_selected"),  # ✅ 新增
                "score": match.get("score"),              # ✅ 新增（排序依据）
                "stake_total": settle["stake_total"],
                "stake_split": settle["stake_split"],
                "hit": settle["hit"],
                "profit": settle["profit"],
                "stoploss": settle["stoploss"],
                "bankroll": bankroll,
                "martingale_level": martingale_level

            }

            results.append(result)

    return results

import numpy as np

# Reward strategy: streak-based + PnL-normalized reward with volatility regime multipliers.
# Contract: compute_reward(env, t) -> float. Env exposes meta, flag_arr, obs_matrix,
# streak counters, and relevant index fields. Side-effects on env (streak counters,
# obs_matrix pnl_target slot) are intentional and live here so each iteration owns its state.

VERSION = "default"
DESCRIPTION = "v1 baseline: streak-based + PnL-normalized reward with volatility regime multipliers."


def compute_reward(env, t):
    curr_action = env.flag_arr[t]
    profit_target = 200
    loss_target = profit_target / 2
    scaled_cost = (0.000125 * abs(env.meta[t][env.psize_idx])) / profit_target
    unrealized_pnl = env.meta[t][env.unrealized_pnl_idx]
    realized_pnl = env.meta[t][env.realized_pnl_idx]

    relative_realized = 0
    relative_unrealized = 0
    if realized_pnl > 0:
        relative_realized = (realized_pnl / profit_target)
    else:
        relative_realized = (realized_pnl / loss_target)
    if unrealized_pnl > 0:
        relative_unrealized = (unrealized_pnl / profit_target)
    else:
        relative_unrealized = (unrealized_pnl / loss_target)

    window = 15
    lookback = min(window, t + 1)
    recent_prices = [env.meta[t - i][env.marketprice_idx] for i in range(lookback)]
    price_range = (max(recent_prices) - min(recent_prices)) / np.mean(recent_prices)

    reward = 0

    # update next timestep in obs with the active positions future pnl data at t+1
    if t != env.ep_len - 1:
        future_pnl = env.meta[t + 1][env.unrealized_pnl_idx]
        if future_pnl < 0:
            relative_pnl = future_pnl / loss_target
        else:
            relative_pnl = future_pnl / profit_target
        env.obs_matrix[t + env.window_size, env.o_pnltarget_idx] = relative_pnl

    # CASE 0: holding no position
    if curr_action == "NP":
        # Threshold must be negative — this is the "loss-cap reached" branch and
        # should only fire after the day's realized PnL is already below -loss_target.
        # With a positive threshold, total_ep_pnl=0 at episode start pinned never-sell
        # agents to -0.001 forever and made CASE 0B/0C unreachable.
        if env.total_ep_pnl <= -loss_target:
            reward = -0.001

        elif price_range <= 0.003:
            if env.total_ep_pnl <= profit_target:
                reward = 0.001
            else:
                reward = 0.01

        elif price_range >= 0.006:
            if env.total_ep_pnl <= profit_target:
                reward = -0.15
            else:
                reward = 0.1

    # CASE 1: holding same position
    elif curr_action == "HP":

        if relative_unrealized >= 0 and relative_unrealized <= 1:
            env.total_p_streak += 1
            env.p_streak += 1
            env.l_streak = 0
            reward = (env.p_streak / window) * relative_unrealized

        elif relative_unrealized >= 1:
            env.total_p_streak += 1
            env.p_streak += 1
            env.l_streak = 0
            reward = 0.1 * relative_unrealized

        elif relative_unrealized < 0:
            env.total_l_streak += 1
            env.l_streak += 1
            env.p_streak = 0

            if relative_unrealized < 0 and relative_unrealized >= -1:
                reward = 0.2 * relative_unrealized
            elif relative_unrealized < -1:
                reward = (env.l_streak / window) * relative_unrealized

        if price_range <= 0.003:
            reward *= 0.8
        elif price_range >= 0.0075:
            reward *= 0.6
        else:
            reward *= 1.5

    # CASE 2: sold position
    elif curr_action in ["LS", "SS"]:

        if relative_realized > 0:
            env.total_p_streak += 1
            total_p_streak = env.total_p_streak / window
            total_l_streak = env.total_l_streak / window

            if relative_realized >= 1:
                reward = abs(total_p_streak - total_l_streak) * relative_realized * 2
            elif relative_realized < 1 and relative_realized >= 0.5:
                reward = abs(total_p_streak - total_l_streak) * relative_realized * 1.5
            else:
                reward = abs(total_p_streak - total_l_streak) * relative_realized * 1

        else:
            env.total_l_streak += 1
            total_l_streak = env.total_l_streak / window
            total_p_streak = env.total_p_streak / window

            if relative_realized <= -1:
                reward = abs(total_p_streak - total_l_streak) * relative_realized * 0.5
            else:
                reward = abs(total_p_streak - total_l_streak) * relative_realized * 0.25

        env.p_streak = 0
        env.l_streak = 0
        env.total_p_streak = 0
        env.total_l_streak = 0

        reward -= scaled_cost

    # CASE 3: bought position
    elif curr_action in ["LB", "SB"]:

        if price_range <= 0.003:
            reward = scaled_cost * -2
        elif price_range >= 0.0075:
            reward = scaled_cost * -3
        else:
            reward -= scaled_cost

    return reward

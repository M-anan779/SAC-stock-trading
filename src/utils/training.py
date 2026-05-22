import os
import gymnasium as gym
import torch
import pandas as pd
from pathlib import Path
from datetime import datetime
from stable_baselines3 import SAC
from environment.intraday_trading_env import TradingEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from torch.utils.tensorboard import SummaryWriter
from model_arch.tcn import TCN


class PnLCallBack(BaseCallback):
    def __init__(self, writer, ma_window, verbose: int = 0):
        super().__init__(verbose)
        self.writer = writer
        self.ma_window = ma_window
        self.episode_pnls = []
        self.episode_count = 0

    def _on_step(self) -> bool:
        # get info dictionary for total pnl for episode and done flag for episode end
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for info, done in zip(infos, dones):
            if done and "episode_pnl" in info:
                ep_pnl = info["episode_pnl"]
                self.episode_count += 1
                self.episode_pnls.append(ep_pnl)
                
                # calculate and log moving average of total pnl per episode on tensorboard
                if len(self.episode_pnls) >= self.ma_window:
                    avg = sum(self.episode_pnls[-self.ma_window:]) / self.ma_window
                    self.writer.add_scalar(f"ep_pnl_ma", avg, self.episode_count)

        return True



def _wrap_normalize(venv, prev_model_path):
    # Normalize rewards to a stable scale (raw rewards span ~[-0.15, +4]; Q-targets
    # otherwise reach ±200 and stress the critic). obs is already in [-1, 1] from the
    # feature pipeline, so norm_obs=False.
    # Save/load stats across splits so the model resumes against the same reward scale
    # it was trained on — without this, the loaded critic sees a hidden distribution
    # shift when the new split's running stats start fresh.
    # gamma must match SAC's gamma for VecNormalize's discounted-return scaling.
    if prev_model_path is not None:
        norm_path = f"{prev_model_path}-vecnormalize.pkl"
        if os.path.exists(norm_path):
            return VecNormalize.load(norm_path, venv)
        # Bail loudly instead of silently re-scaling. The loaded critic's Q-targets
        # were trained against the old reward distribution; a fresh normalizer would
        # corrupt continued training.
        raise FileNotFoundError(
            f"Loading from {prev_model_path} but {norm_path} does not exist. "
            f"Reward normalization stats would silently reset. Either pass a model "
            f"trained with VecNormalize (which saves a -vecnormalize.pkl companion) "
            f"or delete the saved model to start fresh."
        )
    return VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.98)


def _reset_entropy(model, init_value=1.0):
    # SAC.load() restores log_ent_coef and its Adam state, so a model that converged to
    # a low temperature on the previous split inherits that confidence on the next one
    # and stops exploring. Reset the temperature (and its optimizer) so each new split
    # starts with full exploration. Actor/critic weights still carry over.
    if model.ent_coef_optimizer is None:
        return                                                                          # ent_coef was a fixed float; nothing to reset
    model.log_ent_coef = torch.log(
        torch.ones(1, device=model.device) * init_value
    ).requires_grad_(True)
    model.ent_coef_optimizer = torch.optim.Adam(
        [model.log_ent_coef], lr=model.lr_schedule(1)
    )


def train(splits, train_dir, load_path, reward_fn):
    # CUDA name is logged inside train() rather than at module scope so it doesn't
    # fire once per worker when SubprocVecEnv spawns subprocesses (Windows uses spawn,
    # which re-imports this module per worker).
    print(torch.cuda.get_device_name(0))

    log_id = datetime.now().strftime("%m%d-%H%M")
    log_dir = os.path.join("logs", log_id)
    os.makedirs(log_dir, exist_ok=True)
    model = None
    print(f"Using reward strategy: {reward_fn}")

    # train model iteratively through each split (curriculum)
    for split_count, split in enumerate(splits):
        model_path = os.path.join(log_dir, f"model_{split_count}")
        tickers = split["tickers"]
        train_steps = split["timesteps"]
        print(f"Starting split_{split_count}: {tickers}, {train_steps} steps\n")

        # load ticker files and group episodes by date and ticker (each episode is a single trading day involving one ticker)
        episode_list = []
        for file in Path(train_dir).iterdir():
            df = pd.read_csv(file)
            if df["ticker"].iloc[0] not in tickers:
                continue
            for _, group in df.groupby("date"):
                #print(key)
                episode_list.append(group)
        
        # initialize training environment, tensorboard and env callback logging
        # SubprocVecEnv runs each TradingEnv in its own process for true parallel rollout.
        # Each worker gets an interleaved shard of episode_list via the env_fn closure,
        # so workers don't all hold the full list in memory and the buffer sees every episode.
        # n_envs capped at physical core count - oversubscribing CPU-bound envs adds IPC
        # overhead and time-slicing without throughput gain.
        n_envs = 8
        def make_env(rank):
            def _init():
                shard = episode_list[rank::n_envs]
                return Monitor(TradingEnv(
                    tickers=tickers,
                    episode_list=shard,
                    model_path=model_path,
                    validation=False,
                    n_envs=n_envs,
                    num="_",
                    total_steps=train_steps,
                    reward_fn=reward_fn,
                ))
            return _init
        train_env = SubprocVecEnv([make_env(rank) for rank in range(n_envs)])
        # Wrap in VecNormalize before SAC sees it — must be the same source that the
        # model/buffer load below pulls from so all three (weights, buffer, reward stats)
        # stay in sync across curriculum splits.
        if split_count >= 1:
            norm_source = os.path.join(log_dir, f"model_{split_count-1}")
        elif load_path is not None:
            norm_source = str(load_path)
        else:
            norm_source = None
        train_env = _wrap_normalize(train_env, norm_source)
        pnl_writer = SummaryWriter(f"{model_path}-pnl_ma")
        pnl_callback = PnLCallBack(writer=pnl_writer, ma_window=5)

        # load model from previous split in same training run (train the same model iteratively through various splits)
        if split_count >= 1:

            prev_path = os.path.join(log_dir, f"model_{split_count-1}")
            model = SAC.load(prev_path, env=train_env)
            # SAC.load() does not restore the replay buffer. Without this, the critic
            # would start each split with an empty buffer and learning_starts=0 would
            # have it doing gradient steps on near-nothing. Restore the buffer from the
            # previous split and keep learning_starts >= batch_size as a safety floor.
            buffer_path = f"{prev_path}-replay_buffer.pkl"
            if os.path.exists(buffer_path):
                model.load_replay_buffer(buffer_path)
            model.learning_starts = max(model.batch_size, model.learning_starts)
            _reset_entropy(model)

        # first iteration
        else:
            # load model from some previous save
            if load_path is not None:
                model = SAC.load(load_path, env=train_env)
                buffer_path = f"{load_path}-replay_buffer.pkl"
                if os.path.exists(buffer_path):
                    model.load_replay_buffer(buffer_path)
                _reset_entropy(model)
            
            # load base model
            else:           
                model = SAC(
                    policy="MlpPolicy",
                    env=train_env,
                    verbose=1,
                    tensorboard_log=log_dir,
                    policy_kwargs = dict(
                        features_extractor_class=TCN,
                        features_extractor_kwargs=dict(features_dim=128),
                        net_arch=dict(pi=[128, 128], qf=[128, 128]),
                        activation_fn=torch.nn.Tanh,
                        share_features_extractor=False,
                        log_std_init=-2.3,                                      # σ ≈ 0.1
                    ),
                    learning_rate=1e-4,
                    buffer_size=650_000,
                    batch_size=256,
                    learning_starts=35_000,
                    train_freq=1,
                    gradient_steps=8,                                           # 1 grad step per transition with n_envs=8 (UTD 1:1)
                    gamma=0.98,
                    tau=0.005,
                    use_sde=True,
                    sde_sample_freq=20,
                    ent_coef="auto",
                    target_entropy=-0.5,
                )
        
        # begin model training and save (persist replay buffer so the next split can resume against it)
        model.learn(total_timesteps=train_steps, callback=pnl_callback, tb_log_name=f"model_{split_count}-learning")
        model.save(model_path)
        model.save_replay_buffer(f"{model_path}-replay_buffer.pkl")
        train_env.save(f"{model_path}-vecnormalize.pkl")
        




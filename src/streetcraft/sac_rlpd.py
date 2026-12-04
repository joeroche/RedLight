"""Wave 2 one-step SAC replay, critic policy and checkpoint inference helpers."""
from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.sac.policies import SACPolicy

from streetcraft.v2_contract import (
    ACTION_HIGH, ACTION_LOW, OBS_DIM, OBS_SCHEMA_HASH, RewardConfig,
)


# HARD LIMIT: why: fixed Wave 2 per-update demo quotas; drop when: requirement changes.
STRATA = ("low", "medium", "high")
DEMO_QUOTAS = (22, 21, 21)
DEMO_BATCH_SIZE = sum(DEMO_QUOTAS)
DEMO_EPISODES_PER_BAND = 32


def _stratum(difficulty):
    if not np.isfinite(difficulty) or not 0 <= difficulty <= 1:
        raise ValueError(f"No demo stratum for difficulty={difficulty!r}")
    return STRATA[min(2, int(difficulty*3))]


def _immutable_array(values, dtype):
    array = np.asarray(values, dtype=dtype)
    # Immutable backing also prevents a caller from re-enabling the write flag.
    return np.frombuffer(array.tobytes(order="C"), dtype=dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, eq=False)
class StratifiedDemoBank:
    """Contiguous episode rows, with one length and difficulty per episode.

    Supply encoded observations and already SB3-scaled actions. A bootstrap mask
    of one includes the next-state value (including a time-limit truncation).
    """
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    bootstrap_masks: np.ndarray
    episode_lengths: InitVar[Sequence[int]]
    difficulties: InitVar[Sequence[float]]
    _episodes: tuple[np.ndarray, ...] = field(init=False, repr=False)
    bank_hash: str = field(init=False)

    def __post_init__(self, episode_lengths, difficulties):
        groups = {name: [] for name in STRATA}
        start = 0
        for length, difficulty in zip(episode_lengths, difficulties, strict=True):
            if not isinstance(length, (int, np.integer)) or length <= 0:
                raise ValueError("episode_lengths must contain positive integers")
            groups[_stratum(difficulty)].append((start, int(length)))
            start += int(length)

        digest = hashlib.sha256(OBS_SCHEMA_HASH.encode("ascii"))
        episodes = []
        for name, group in groups.items():
            if not group:
                raise ValueError(f"Required demo stratum {name} is empty")
            table = _immutable_array(group, "<i8")
            episodes.append(table)
            digest.update(len(table).to_bytes(8, "little"))
            digest.update(memoryview(table))
        object.__setattr__(self, "_episodes", tuple(episodes))

        for name, width in (("observations", OBS_DIM), ("actions", 2), ("rewards", 1),
                            ("next_observations", OBS_DIM), ("bootstrap_masks", 1)):
            array = _immutable_array(getattr(self, name), "<f4")
            if array.shape != (start, width) or not np.isfinite(array).all():
                raise ValueError(f"{name} must be finite with shape {(start, width)}")
            object.__setattr__(self, name, array)
            digest.update(memoryview(array))
        if np.any(np.abs(self.actions) > 1):
            raise ValueError("Demo actions must be SB3-scaled to [-1, 1]")
        if not np.all((self.bootstrap_masks == 0) | (self.bootstrap_masks == 1)):
            raise ValueError("bootstrap_masks must be zero or one")
        object.__setattr__(self, "bank_hash", digest.hexdigest())

    @classmethod
    def build(cls, env, controller_factory, seed=1000):
        """Collect 96 complete episodes: 32 in each equal difficulty band.

        The caller supplies a state-feedback controller factory, resets its state
        per episode, and owns the environment. No replay pickle is written.
        """
        # HARD LIMIT: why: reserve validation and development for evaluation; drop when: requirement changes.
        if not 1000 <= seed <= 5000 - 3 * DEMO_EPISODES_PER_BAND:
            raise ValueError("Demo seeds must fit in 1000..4999")
        rows = {k: [] for k in ("observations", "actions", "rewards", "next_observations", "bootstrap_masks")}
        lengths, difficulties = [], []
        for band in range(3):
            for index in range(DEMO_EPISODES_PER_BAND):
                difficulty = (band+(index+.5)/DEMO_EPISODES_PER_BAND)/3
                obs, _ = env.reset(seed=seed+len(lengths), options={"difficulty": difficulty})
                controller = controller_factory()
                length = 0
                while True:
                    action = np.asarray(controller(env.get_physical_state()), dtype=np.float32)
                    nxt, reward, terminated, truncated, _ = env.step(action)
                    for key, value in zip(rows, (obs, action, [reward], nxt, [float(not terminated)])):
                        rows[key].append(value)
                    obs = nxt
                    length += 1
                    if terminated or truncated:
                        break
                lengths.append(length)
                difficulties.append(difficulty)
        return cls(**rows, episode_lengths=lengths, difficulties=difficulties)

    @classmethod
    def load(cls, path, reward_config=None):
        """Load the frozen archive. Reprice identical transitions for each reward MDP."""
        from streetcraft.exp_graph import physics_hash
        config = RewardConfig.from_overrides(reward_config)
        with np.load(path, allow_pickle=False) as z:
            if str(z["physics_hash"]) != physics_hash():
                raise ValueError("Frozen demo physics source mismatch")
            lengths, seeds, difficulties = z["episode_lengths"], z["seeds"], z["difficulties"]
            # HARD LIMIT: why: every arm uses the same public 32/32/32 split; drop when: requirement changes.
            if (str(z["obs_schema_hash"]) != OBS_SCHEMA_HASH or seeds.shape != (96,)
                    or len(set(seeds)) != 96 or seeds.dtype.kind not in "iu"
                    or seeds.min() < 1000 or seeds.max() >= 5000 or len(lengths) != 96
                    or [_stratum(d) for d in difficulties].count("low") != 32
                    or [_stratum(d) for d in difficulties].count("medium") != 32
                    or len(difficulties) != 96):
                raise ValueError("Invalid frozen v2 demo split or observation schema")
            original = RewardConfig(**json.loads(str(z["reward_config"])))
            rewards = z["rewards"] if config == original else reprice(z, config)
            return cls(observations=z["observations"], next_observations=z["next_observations"],
                       actions=z["actions"], rewards=rewards, bootstrap_masks=z["bootstrap_masks"],
                       episode_lengths=lengths, difficulties=difficulties)

    def sample_indices(self) -> np.ndarray:
        """Choose episodes uniformly with replacement, then a uniform row in each."""
        rows = []
        for table, quota in zip(self._episodes, DEMO_QUOTAS, strict=True):
            starts, lengths = table[np.random.randint(len(table), size=quota)].T
            rows.append(starts + np.random.randint(lengths))
        return np.concatenate(rows)


def reprice(archive, cfg):
    """Evaluate the simulator's reward equation on recorded physical substeps."""
    progress, clear, sidewalk_s, stall_s = archive["features"].T
    rewards = (progress * cfg.progress_reward_per_meter + clear * cfg.clear_reward
               - sidewalk_s * cfg.sidewalk_cost_per_second - stall_s * cfg.junction_stall_cost_per_second)
    dt = float(archive["physics_dt"])
    row, time = archive["oncoming"].T
    escalation = np.clip(time - cfg.oncoming_grace_seconds, 0, cfg.oncoming_escalation_max)
    np.add.at(rewards, row.astype(int), -cfg.oncoming_cost_per_second * (1 + escalation) * dt)
    row, gap, vx, speed = archive["follow"].T
    safe = np.maximum(cfg.following_min_gap_meters, cfg.following_headway_seconds * np.maximum(0, vx)
                      + np.maximum(0, vx - speed)**2 / cfg.following_closing_denominator)
    cost = cfg.following_cost_per_second * (gap < safe)
    cost += cfg.bumper_cost_per_second * ((gap < cfg.bumper_gap_meters) & (vx > cfg.bumper_min_speed_mps))
    np.add.at(rewards, row.astype(int), -cost * dt)
    row, tier, first, speed2 = archive["impacts"].T
    base = np.array([cfg.vru_B, cfg.vehicle_B, cfg.property_B,cfg.goose_B,cfg.goose_B])
    coeff = np.array([cfg.vru_k, cfg.vehicle_k, cfg.property_k,cfg.goose_k,cfg.goose_k])
    np.add.at(rewards, row.astype(int), -(first * base[tier.astype(int)] + speed2 * coeff[tier.astype(int)]))
    return rewards.astype(np.float32)[:, None]


class MixedReplayBuffer(ReplayBuffer):
    """Stock online ring plus an externally attached immutable demo bank."""

    def __init__(self, buffer_size, observation_space, action_space, device="auto", n_envs=1,
                 optimize_memory_usage=False, handle_timeout_termination=True, *, demo_batch_size=DEMO_BATCH_SIZE):
        if optimize_memory_usage or not handle_timeout_termination:
            raise ValueError("Mixed replay requires separate next observations and timeout handling")
        if demo_batch_size not in (0, DEMO_BATCH_SIZE):
            raise ValueError(f"demo_batch_size must be 0 or {DEMO_BATCH_SIZE}")
        super().__init__(buffer_size, observation_space, action_space, device, n_envs,
                         optimize_memory_usage=False, handle_timeout_termination=True)
        self.demo_batch_size = demo_batch_size
        self.demo_bank: StratifiedDemoBank | None = None

    def attach_demo_bank(self, bank: StratifiedDemoBank) -> None:
        self.demo_bank = bank

    def get_sampler_state(self):
        """Snapshot NumPy's process-wide RNG, used by stock SB3 and demo sampling."""
        return np.random.get_state()

    def set_sampler_state(self, state):
        """Restore the process-wide RNG after restoring online rows and attaching the bank."""
        np.random.set_state(state)

    def sample(self, batch_size, env=None) -> ReplayBufferSamples:
        assert env is None, "Mixed replay requires fixed physical scaling (env=None)"
        if self.demo_batch_size == 0:
            return super().sample(batch_size, env)
        bank = self.demo_bank
        if bank is None:
            raise ValueError("Attach a demo bank before sampling mixed replay")
        if batch_size < self.demo_batch_size:
            raise ValueError(f"Mixed batch_size must be at least {self.demo_batch_size}")
        online = super().sample(batch_size - self.demo_batch_size, env)
        rows = bank.sample_indices()

        def combine(tensor, values):
            return torch.cat((tensor, self.to_torch(values, copy=False)), dim=0)

        return ReplayBufferSamples(
            observations=combine(online.observations, bank.observations[rows]),
            actions=combine(online.actions, bank.actions[rows]),
            next_observations=combine(online.next_observations, bank.next_observations[rows]),
            dones=combine(online.dones, 1 - bank.bootstrap_masks[rows]),
            rewards=combine(online.rewards, bank.rewards[rows]),
            discounts=None,
        )


class LayerNormSACPolicy(SACPolicy):
    """Apply LayerNorm to the hidden Linear/ReLU pairs of each stock Q head."""

    def make_critic(self, features_extractor=None):
        critic = super().make_critic(features_extractor)
        for i, head in enumerate(critic.q_networks):
            layers = []
            for layer in head:
                if isinstance(layer, nn.ReLU) and layers and isinstance(layers[-1], nn.Linear):
                    layers.append(nn.LayerNorm(layers[-1].out_features))
                layers.append(layer)
            normalized = nn.Sequential(*layers).to(self.device)
            setattr(critic, f"qf{i}", normalized)
            critic.q_networks[i] = normalized
        return critic


class CachedEntropyFloorMixin:
    """Place before TimedSAC in the MRO to reuse its optimizer post-step hook."""

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["_entropy_floor_key", "_entropy_log_floor"]

    @torch.no_grad()
    def _clamp_entropy_floor(self, *_):
        minimum = self.ent_coef_min
        if self.ent_coef_min_end is not None:
            minimum += (self.ent_coef_min_end - minimum) * (1 - self._current_progress_remaining)
        if minimum <= 0:
            return
        log_alpha = self.log_ent_coef
        key = (float(minimum), log_alpha.device, log_alpha.dtype)
        if getattr(self, "_entropy_floor_key", None) != key:
            # Near alpha=1, many adjacent log values can have the same rounded exp.
            alpha = log_alpha.new_tensor(minimum)
            infinity = torch.full_like(alpha, torch.inf)
            if alpha.item() < minimum:
                alpha = torch.nextafter(alpha, infinity)
            floor = alpha.log()
            while floor.exp().item() < minimum:
                floor = torch.nextafter(floor, infinity)
            self._entropy_floor_key = key
            self._entropy_log_floor = floor
        log_alpha.clamp_(min=self._entropy_log_floor)


@torch.inference_mode()
def score_action_fan(model, obs, candidate_actions) -> np.ndarray:
    """Return the smaller online critic Q for each physical action in input order."""
    obs = np.asarray(obs)
    if (obs.shape != (OBS_DIM,) or obs.dtype.kind not in "fiu" or not np.isfinite(obs).all()
            or np.any(obs > np.finfo(np.float32).max) or np.any(obs < -np.finfo(np.float32).max)):
        raise ValueError(f"obs must be a finite ({OBS_DIM},) observation")
    actions = np.asarray(candidate_actions)
    if actions.ndim != 2 or actions.shape[1] != 2 or not len(actions):
        raise ValueError("candidate_actions must have nonempty shape (N, 2)")
    space = model.action_space
    if (actions.dtype.kind not in "fiu" or not np.isfinite(actions).all()
            or np.any(actions < space.low) or np.any(actions > space.high)):
        raise ValueError("candidate_actions must be finite and within physical action bounds")
    policy = model.policy
    state, _ = policy.obs_to_tensor(obs.astype(np.float32, copy=False))
    scaled = torch.as_tensor(policy.scale_action(actions), dtype=torch.float32, device=state.device)
    values = policy.critic(state.expand(len(actions), -1), scaled)
    return torch.stack(values).amin(dim=0).flatten().cpu().float().numpy()


def compute_v2_inference_hash(policy_class=LayerNormSACPolicy, action_space=None, reward_config=None) -> str:
    """Fingerprint the v2 policy interface and MDP sources used for inference."""
    low, high = (ACTION_LOW, ACTION_HIGH) if action_space is None else (action_space.low, action_space.high)
    from dataclasses import asdict
    config = RewardConfig.from_overrides(reward_config)
    interface = (asdict(config), OBS_SCHEMA_HASH, policy_class.__name__, list(map(float, low)), list(map(float, high)))
    digest = hashlib.sha256(json.dumps(interface, separators=(",", ":"), allow_nan=False).encode())
    for name in ("v2_contract.py", "env.py", "actors.py", "scene_builder.py", "sac_rlpd.py"):
        path = Path(__file__).with_name(name)
        if name == "sac_rlpd.py" and not path.exists():
            continue
        digest.update(name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()

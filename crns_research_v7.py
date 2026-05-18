import time
import random
import threading
import dataclasses
from dataclasses import dataclass
from collections import deque, namedtuple
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim

# =========================
# LIVE STATE  (dashboard bridge)
# =========================
LIVE_STATE: dict = {
    "spectrum":      np.zeros(64),
    "pu_state":      np.zeros(64),
    "actions":       np.zeros(12, dtype=np.int64),
    "throughput":    0,
    "collision":     0,        
    "su_collision":  0,        
    "reward":        0.0,
    "backlog":       [0] * 12,
    "step":          0,
    "episode":       0,                 
}

LIVE_LOCK = threading.Lock()

def update_live_state(key: str, value) -> None:
    with LIVE_LOCK:
        LIVE_STATE[key] = value

def read_live_state(key: str, default=None):
    with LIVE_LOCK:
        return LIVE_STATE.get(key, default)


# =========================
# CONFIG
# =========================
@dataclass
class CFG:
    seed: int = 7

    # Spectrum
    n_channels: int = 64
    samples_per_sense: int = 256
    snr_db: float = 0.0
    noise_var: float = 1.0
    fading: str = "rayleigh"       
    rician_k: float = 3.0
    pathloss_alpha: float = 2.2
    distance_min: float = 10.0
    distance_max: float = 200.0
    tx_power: float = 1.0

    # PU occupancy (ON/OFF Markov per channel)
    pu_on_stay_prob: float = 0.85
    pu_off_stay_prob: float = 0.85
    pu_init_on_prob: float = 0.20

    # Secondary users
    n_su: int = 12

    # Internet traffic per SU
    arrival_rate: float = 0.8
    packet_size: float = 1.0
    max_queue: int = 200
    rate_per_slot: float = 1.0

    # Episodes
    episodes: int = 20
    steps_per_episode: int = 50

    # Reward shaping
    r_success: float = 10.0
    r_collision: float = -4.0      
    r_su_collision: float = -1.5   
    r_queue_penalty: float = -0.02  

    # Sensing
    use_cnn_sensing: bool = True
    cnn_train_samples: int = 300    
    cnn_test_samples: int = 500     
    cnn_epochs: int = 3
    pfa_target: float = 0.10

    
    use_action_masking: bool = True

    
    use_rl: bool = True
    gamma: float = 0.95
    lr: float = 5e-4
    
    batch_size: int = 64           
    replay_capacity: int = 20_000   
    warmup_steps: int = 64          
    train_every: int = 1
    
   .
    target_update_every: int = 100 
    grad_clip: float = 5.0

    
    eps_start: float = 1.0
    eps_end: float = 0.05
    
    eps_decay_steps: int = 600      

    # Baselines
    run_random_baseline: bool = True
    run_greedy_baseline: bool = True

    # GUI throttle
    gui_update_interval: float = 0.05


cfg = CFG()

STATE_DIM = cfg.n_channels + 5    

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

np.random.seed(cfg.seed)
random.seed(cfg.seed)
torch.manual_seed(cfg.seed)


# =========================
# SIGNAL AND CHANNEL HELPERS
# =========================

def db2lin(x_db: float) -> float:
    return 10.0 ** (x_db / 10.0)

def complex_noise(rng: np.random.Generator, n: int, var: float) -> np.ndarray:
    s = np.sqrt(var / 2)
    return rng.normal(0, s, n) + 1j * rng.normal(0, s, n)

def fading_coeff(rng: np.random.Generator, fading: str, k: float) -> complex:
    if fading == "awgn":
        return 1.0 + 0j
    if fading == "rayleigh":
        return rng.normal(0, np.sqrt(0.5)) + 1j * rng.normal(0, np.sqrt(0.5))
    if fading == "rician":
        h_sc = rng.normal(0, np.sqrt(0.5)) + 1j * rng.normal(0, np.sqrt(0.5))
        return np.sqrt(k / (k + 1)) + np.sqrt(1 / (k + 1)) * h_sc
    raise ValueError(f"Unknown fading: {fading}")

def pathloss(d: float, alpha: float) -> float:
    return 1.0 / (d ** alpha)

def generate_samples(occupied: int, n: int, snr_db: float, noise_var: float,
                     fading: str, k: float, alpha: float,
                     dmin: float, dmax: float, tx_power: float,
                     rng: np.random.Generator) -> np.ndarray:
    """H0 (occupied=0): noise only.  H1: signal + noise with fading + pathloss."""
    w = complex_noise(rng, n, noise_var)
    if occupied == 0:
        return w
    snr_lin = db2lin(snr_db)
    d       = float(rng.uniform(dmin, dmax))
    pl      = pathloss(d, alpha)
    sig_var = snr_lin * noise_var
    s = complex_noise(rng, n, sig_var)        
    h = fading_coeff(rng, fading, k)
    s = np.sqrt(tx_power * pl) * h * s
    return s + w


# =========================
# SENSING HELPERS
# =========================

def energy_detector(x: np.ndarray) -> float:
    return float(np.mean(np.abs(x) ** 2))

def estimate_energy_threshold(noise_var: float, n: int, pfa: float) -> float:
    from scipy.stats import norm
    return float(noise_var + norm.isf(pfa) * noise_var / np.sqrt(n))

def fft_feature(x: np.ndarray) -> np.ndarray:
    mag = np.abs(np.fft.fft(x)).astype(np.float32)
    return mag / (mag.mean() + 1e-9)


# =========================
# PU MARKOV PROCESS
# =========================
class PrimaryUserProcess:
    def __init__(self, cfg: CFG, rng: np.random.Generator):
        self.cfg  = cfg
        self.rng  = rng
        self.state = (rng.random(cfg.n_channels) < cfg.pu_init_on_prob).astype(np.int8)

    def step(self) -> np.ndarray:
        s = self.state.copy()
       
        stay = np.where(s == 1, self.cfg.pu_on_stay_prob, self.cfg.pu_off_stay_prob)
        flip = self.rng.random(self.cfg.n_channels) >= stay
        s[flip] = 1 - s[flip]
        self.state = s
        return self.state


# =========================
# INTERNET QUEUE PER SU
# =========================
class InternetQueue:
    def __init__(self, cfg: CFG, rng: np.random.Generator):
        self.cfg         = cfg
        self.rng         = rng
        self.q           = deque()
        self.dropped     = 0
        self.total_delay = 0
        self.sent        = 0
        self.t           = 0

    def arrivals(self):
        for _ in range(self.rng.poisson(self.cfg.arrival_rate)):
            if len(self.q) < self.cfg.max_queue:
                self.q.append({"remain": self.cfg.packet_size, "t_in": self.t})
            else:
                self.dropped += 1

    def serve(self, units: float):
        rem = units
        while rem > 0 and self.q:
            pkt  = self.q[0]
            take = min(rem, pkt["remain"])
            pkt["remain"] -= take
            rem            -= take
            if pkt["remain"] <= 1e-9:
                self.q.popleft()
                self.sent        += 1
                self.total_delay += (self.t - pkt["t_in"] + 1)

    def tick(self):
        self.t += 1

    @property
    def backlog(self) -> int:
        return len(self.q)

    def avg_delay(self) -> float:
        return 0.0 if self.sent == 0 else self.total_delay / self.sent


# =========================
# CNN SPECTRUM SENSING
# =========================
class SpectrumCNN(nn.Module):
    """1-D CNN on FFT magnitude.  Input: (B, 1, NFFT)  →  logits: (B, 2)."""
    def __init__(self, nfft: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear((nfft // 4) * 64, 128), nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


def build_cnn_dataset(cfg: CFG, rng: np.random.Generator, n: int):
    X = np.zeros((n, cfg.samples_per_sense), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        occ  = int(rng.random() < 0.5)
        sam  = generate_samples(occ, cfg.samples_per_sense, cfg.snr_db,
                                cfg.noise_var, cfg.fading, cfg.rician_k,
                                cfg.pathloss_alpha, cfg.distance_min,
                                cfg.distance_max, cfg.tx_power, rng)
        X[i] = fft_feature(sam)
        y[i] = occ
    return X[:, None, :], y   


def train_cnn_sensing(cfg: CFG, rng: np.random.Generator):
    model   = SpectrumCNN(cfg.samples_per_sense).to(device)
    opt     = optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    Xtr, ytr = build_cnn_dataset(cfg, rng, cfg.cnn_train_samples)
    Xte, yte = build_cnn_dataset(cfg, rng, cfg.cnn_test_samples)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.int64,   device=device)

    model.train()
    bs = 256
    for _ in range(cfg.cnn_epochs):
        idx = torch.randperm(len(Xtr_t), device=device)
        for i in range(0, len(Xtr_t), bs):
            b   = idx[i:i+bs]
            loss = loss_fn(model(Xtr_t[b]), ytr_t[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        Xte_t = torch.tensor(Xte, dtype=torch.float32, device=device)
        pred  = torch.argmax(model(Xte_t), dim=1).cpu().numpy()

    tn = int(np.sum((yte == 0) & (pred == 0)))
    fp = int(np.sum((yte == 0) & (pred == 1)))
    fn = int(np.sum((yte == 1) & (pred == 0)))
    tp = int(np.sum((yte == 1) & (pred == 1)))
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
    pd_ = tp / (tp + fn + 1e-9)
    pfa = fp / (fp + tn + 1e-9)
    print(f"  [CNN]  Acc={acc:.3f}  Pd={pd_:.3f}  Pfa={pfa:.3f}")
    return model, {"Acc": acc, "Pd": pd_, "Pfa": pfa}


def cnn_predict(model: SpectrumCNN, fft_mag: np.ndarray) -> int:
    x = torch.tensor(fft_mag[None, None, :], dtype=torch.float32, device=device)
    with torch.no_grad():
        return int(torch.argmax(model(x), dim=1).item())


# =========================
# STATE REPRESENTATION
# =========================
def make_state(perceived: np.ndarray,
               backlog: int,
               last_outcome: int,
               su_id: int,
               cfg: CFG) -> np.ndarray:
    """
    69-dim state vector per agent:
      perceived[0..63]  — binary per-channel busy estimate  (64)
      backlog_norm       — queue fill ratio                  (1)
      last_outcome_OH    — one-hot {0=idle,1=success,2=PU}  (3)
      su_id_norm         — normalised agent index            (1)
    """
    bl_norm = min(1.0, backlog / max(1, cfg.max_queue))
    oh      = np.zeros(3, dtype=np.float32)
    oh[int(last_outcome)] = 1.0
    id_norm = float(su_id) / max(1, cfg.n_su - 1)
    return np.concatenate([perceived.astype(np.float32),
                           [bl_norm], oh, [id_norm]])   


# =========================
# DUELING Q-NETWORK
# =========================
class DuelingQNet(nn.Module):
    def __init__(self, state_dim: int, n_actions: int):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256),       nn.ReLU(),
        )
        self.value = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        self.adv   = nn.Sequential(nn.Linear(256, 128), nn.ReLU(),
                                   nn.Linear(128, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.feature(x)
        v = self.value(f)
        a = self.adv(f)
        return v + (a - a.mean(dim=1, keepdim=True))


# =========================
# REPLAY BUFFER
# =========================
Transition = namedtuple("Transition", ["s", "a", "r", "ns", "done"])

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, ns, done):
        self.buf.append(Transition(
            np.array(s, dtype=np.float32),
            int(a), float(r),
            np.array(ns, dtype=np.float32),
            float(done)
        ))

    def sample(self, batch_size: int) -> Transition:
        
        batch = random.sample(list(self.buf), batch_size)
        return Transition(*zip(*batch))

    def __len__(self) -> int:
        return len(self.buf)


# =========================
# SINGLE SU AGENT  (owns its own nets + buffer)
# =========================
class SUAgent:
    """
    One Independent DQN agent for a single Secondary User.
    Agents do NOT share weights — true IQL (Independent Q-Learning).
    """
    def __init__(self, su_id: int, state_dim: int, n_actions: int, cfg: CFG):
        self.su_id    = su_id
        self.cfg      = cfg
        self.n_actions = n_actions

        self.q  = DuelingQNet(state_dim, n_actions).to(device)
        self.qt = DuelingQNet(state_dim, n_actions).to(device)
        self.qt.load_state_dict(self.q.state_dict())
        self.qt.eval()

        self.opt = optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.rb  = ReplayBuffer(cfg.replay_capacity)

        self._train_calls = 0

    # ---- action selection ----
    def select_action(self,
                      state: np.ndarray,
                      eps: float,
                      perceived: np.ndarray,
                      rng: np.random.Generator) -> int:
        """
        Epsilon-greedy with optional action masking.
        Masking: channels sensed as busy (perceived==1) get Q-value → -inf,
        so the agent never picks them → eliminates SU-PU overlap.
        """
        if rng.random() < eps:
           
            if self.cfg.use_action_masking:
                free = np.where(perceived == 0)[0]
                if len(free) == 0:
                    free = np.arange(self.n_actions)
                return int(rng.choice(free))
            return int(rng.integers(0, self.n_actions))

        with torch.no_grad():
            st     = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            q_vals = self.q(st).squeeze(0)                    # (n_actions,)

            if self.cfg.use_action_masking:
                mask = torch.tensor(perceived, dtype=torch.float32, device=device)
                q_vals = q_vals - mask * 1e9                  # block busy channels

            return int(torch.argmax(q_vals).item())

    # ---- store experience ----
    def store(self, s, a, r, ns, done):
        self.rb.push(s, a, r, ns, done)

    # ---- training step ----
    def train_step(self) -> Optional[float]:
        if len(self.rb) < self.cfg.warmup_steps:
            return None
        if self._train_calls % self.cfg.train_every != 0:
            self._train_calls += 1
            return None

        batch = self.rb.sample(self.cfg.batch_size)
        s_t   = torch.tensor(np.array(batch.s),    dtype=torch.float32, device=device)
        a_t   = torch.tensor(np.array(batch.a),    dtype=torch.int64,   device=device)
        r_t   = torch.tensor(np.array(batch.r),    dtype=torch.float32, device=device)
        ns_t  = torch.tensor(np.array(batch.ns),   dtype=torch.float32, device=device)
        d_t   = torch.tensor(np.array(batch.done), dtype=torch.float32, device=device)

        with torch.no_grad():
            # Double DQN: online selects, target evaluates
            best_a = torch.argmax(self.q(ns_t), dim=1, keepdim=True)
            q_next = self.qt(ns_t).gather(1, best_a).squeeze(1)
            target = r_t + self.cfg.gamma * q_next * (1.0 - d_t)

        q_curr = self.q(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
        loss   = nn.functional.smooth_l1_loss(q_curr, target)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.grad_clip)
        self.opt.step()

        self._train_calls += 1

        # Sync target network periodically (skip call 0 — nets are identical at init)
        if self._train_calls % self.cfg.target_update_every == 0:
            self.qt.load_state_dict(self.q.state_dict())

        return float(loss.item())


# =========================
# EXPLORATION SCHEDULE
# =========================
def eps_by_step(step: int, cfg: CFG) -> float:
    frac = min(1.0, step / max(1, cfg.eps_decay_steps))
    return float(cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start))


# =========================
# BASELINE POLICIES
# =========================
def policy_random(cfg: CFG, rng: np.random.Generator,
                  perceived: np.ndarray, _energies: np.ndarray) -> int:
    free = np.where(perceived == 0)[0]
    return int(rng.choice(free)) if len(free) else int(rng.integers(0, cfg.n_channels))

def policy_greedy(cfg: CFG, rng: np.random.Generator,
                  perceived: np.ndarray, energies: np.ndarray) -> int:
    free = np.where(perceived == 0)[0]
    if len(free) == 0:
        return int(rng.integers(0, cfg.n_channels))
    return int(free[np.argmin(energies[free])])


# =========================
# MAIN SIMULATION LOOP
# =========================
def run_once(cfg: CFG, mode: str, pretrained_cnn=None) -> dict:
    """
    Full episode loop.  Returns dict with all keys plot_results expects.
    mode: "RL" | "RANDOM" | "GREEDY"
    pretrained_cnn: pass a SpectrumCNN trained in advance to avoid re-training
                    per mode (saves ~2× CNN training time).
    """
    rng       = np.random.default_rng(cfg.seed)
    pu        = PrimaryUserProcess(cfg, rng)
    queues    = [InternetQueue(cfg, rng) for _ in range(cfg.n_su)]
    threshold = estimate_energy_threshold(cfg.noise_var, cfg.samples_per_sense,
                                          cfg.pfa_target)

    # ---- CNN sensing ----
    .
    cnn_model = None
    if cfg.use_cnn_sensing:
        if pretrained_cnn is not None:
            cnn_model = pretrained_cnn         
        else:
            print(f"\n[{mode}] Training CNN spectrum sensor…")
            cnn_model, _ = train_cnn_sensing(cfg, rng)

    # ---- Multi-agent setup ----
    state_dim = cfg.n_channels + 5   # 69
    agents: List[SUAgent] = []
    if mode == "RL":
        for i in range(cfg.n_su):
            agents.append(SUAgent(i, state_dim, cfg.n_channels, cfg))
        print(f"[{mode}] Initialised {cfg.n_su} independent DQN agents "
              f"(state_dim={state_dim}).")

    global_step  = 0
    last_outcome = [0] * cfg.n_su
    last_gui_t   = time.time()

    total_steps = cfg.episodes * cfg.steps_per_episode
    pu_heatmap  = np.zeros((total_steps, cfg.n_channels), dtype=np.int8)

    rewards_curve      = []
    throughput_curve   = []
    pu_collision_curve = []
    su_collision_curve = []
    avg_delay_curve    = []
    backlog_curve      = []   

    pbar = tqdm(total=total_steps, desc=f"Sim-{mode}", ncols=100)

    for ep in range(cfg.episodes):
        ep_reward  = 0.0
        ep_pu_col  = 0
        ep_su_col  = 0
        ep_success = 0

        for _ in range(cfg.steps_per_episode):
            pbar.update(1)

            # --- packet arrivals ---
            for qx in queues:
                qx.arrivals()

            # --- PU dynamics ---
            pu_state = pu.step()
            pu_heatmap[global_step] = pu_state

            # --- spectrum sensing (shared observation) ---
        
            energies   = np.zeros(cfg.n_channels, dtype=np.float32)
            fft_feats  = np.zeros((cfg.n_channels, cfg.samples_per_sense),
                                  dtype=np.float32)
            for c in range(cfg.n_channels):
                sam = generate_samples(
                    int(pu_state[c]), cfg.samples_per_sense,
                    cfg.snr_db, cfg.noise_var, cfg.fading, cfg.rician_k,
                    cfg.pathloss_alpha, cfg.distance_min, cfg.distance_max,
                    cfg.tx_power, rng)
                energies[c]   = energy_detector(sam)
                fft_feats[c]  = fft_feature(sam)

            if cfg.use_cnn_sensing and cnn_model is not None:
                
                x_batch  = torch.tensor(fft_feats[:, None, :],
                                        dtype=torch.float32, device=device)
                with torch.no_grad():
                    perceived = (torch.argmax(cnn_model(x_batch), dim=1)
                                 .cpu().numpy().astype(np.int8))
            else:
                perceived = (energies > threshold).astype(np.int8)

            perceived_f = perceived.astype(np.float32)  

            # --- action selection (each agent independently) ---
            actions        = np.zeros(cfg.n_su, dtype=np.int64)
            current_states = []
            eps            = eps_by_step(global_step, cfg) if mode == "RL" else 0.0

            for i in range(cfg.n_su):
                s = make_state(perceived_f, queues[i].backlog,
                               last_outcome[i], i, cfg)
                current_states.append(s)

                if mode == "RANDOM":
                    actions[i] = policy_random(cfg, rng, perceived, energies)
                elif mode == "GREEDY":
                    actions[i] = policy_greedy(cfg, rng, perceived, energies)
                else:
                    actions[i] = agents[i].select_action(s, eps, perceived, rng)

            # --- collision detection ---
            counts       = np.bincount(actions, minlength=cfg.n_channels)
            su_col_mask  = np.array([counts[a] > 1 for a in actions], dtype=bool)

            # --- outcomes & rewards ---
            step_reward_sum = 0.0

            for i in range(cfg.n_su):
                a = int(actions[i])
                s = current_states[i]

                # PU collision check  (the only way a PU collision happens is if
                
                if pu_state[a] == 1:
                    outcome = 2                 
                    r       = cfg.r_collision
                    ep_pu_col += 1
                else:
                    outcome = 1                
                    r       = cfg.r_success
                    ep_success += 1
                    queues[i].serve(cfg.rate_per_slot)

                # SU-SU collision penalty (both parties penalised)
                if su_col_mask[i]:
                    r += cfg.r_su_collision
                    ep_su_col += 1

                # Queue backlog penalty
                r += cfg.r_queue_penalty * queues[i].backlog

                step_reward_sum += r
                ep_reward       += r

                # Store transition & train (RL only)
                if mode == "RL":
                    ns = make_state(perceived_f, queues[i].backlog,
                                    outcome, i, cfg)
                    agents[i].store(s, a, r, ns, False)
                    agents[i].train_step()

                last_outcome[i] = outcome

            # --- per-step backlog ---
            avg_bl = float(np.mean([qx.backlog for qx in queues]))
            backlog_curve.append(avg_bl)

            # --- dashboard update (throttled) ---
            now = time.time()
            if now - last_gui_t >= cfg.gui_update_interval:
                update_live_state("spectrum",     energies.copy())
                update_live_state("pu_state",     pu_state.copy())
                update_live_state("actions",      actions.copy())
                update_live_state("throughput",   ep_success)
                update_live_state("collision",    ep_pu_col)
                update_live_state("su_collision", ep_su_col)      
                update_live_state("episode",      ep)             
                update_live_state("backlog",      [qx.backlog for qx in queues])
                update_live_state("step",         global_step)
                update_live_state("reward",       step_reward_sum / cfg.n_su)
                last_gui_t = now

            global_step += 1
            for qx in queues:
                qx.tick()

        # --- end-of-episode metrics ---
        n_dec = cfg.steps_per_episode * cfg.n_su
        n_slt = cfg.steps_per_episode

        rewards_curve.append(ep_reward / n_dec)
        throughput_curve.append(ep_success / n_slt)
        pu_collision_curve.append(ep_pu_col / n_dec)
        su_collision_curve.append(ep_su_col / n_dec)
        avg_delay_curve.append(float(np.mean([qx.avg_delay() for qx in queues])))

    pbar.close()

    # --- aggregate ---
    packets_sent    = sum(qx.sent    for qx in queues)
    packets_dropped = sum(qx.dropped for qx in queues)
    overall_delay   = (sum(qx.total_delay for qx in queues)
                       / max(1, packets_sent))

    return {
        "mode":               mode,
        "success_rate":       float(np.mean(throughput_curve)),
        "pu_collision_rate":  float(np.mean(pu_collision_curve)),
        "su_collision_rate":  float(np.mean(su_collision_curve)),
        "packets_sent":       packets_sent,
        "packets_dropped":    packets_dropped,
        "avg_delay":          overall_delay,
        "rewards_curve":      rewards_curve,
        "throughput_curve":   throughput_curve,
        "pu_collision_curve": pu_collision_curve,
        "su_collision_curve": su_collision_curve,
        "avg_delay_curve":    avg_delay_curve,
        "backlog_curve":      backlog_curve,
        "pu_heatmap":         pu_heatmap[:global_step],
    }


# =========================
# RESULTS AND PLOTTING
# =========================
def plot_results(metrics_list: List[dict]):
    print("\n=== Summary Comparison ===")
    lines = []
    for m in metrics_list:
        line = (f"[{m['mode']}] "
                f"success={m['success_rate']:.3f} | "
                f"PU-coll={m['pu_collision_rate']:.4f} | "
                f"SU-coll={m['su_collision_rate']:.4f} | "
                f"sent={m['packets_sent']} | "
                f"drop={m['packets_dropped']} | "
                f"delay={m['avg_delay']:.2f}")
        print(line)
        lines.append(line)

    with open("results_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    def _save(name, ylabel, key, title):
        plt.figure()
        for m in metrics_list:
            if m[key]:
                plt.plot(m[key], label=m["mode"])
        plt.title(title); plt.xlabel("Episode"); plt.ylabel(ylabel)
        plt.grid(True); plt.legend(); plt.tight_layout()
        plt.savefig(name + ".png"); plt.close()

    _save("reward_curve",       "Avg Reward",      "rewards_curve",      "Reward per Episode")
    _save("throughput_curve",   "Packets/slot",    "throughput_curve",   "Throughput per Episode")
    _save("pu_collision_rate",  "Rate",            "pu_collision_curve", "PU Collision Rate")
    _save("su_collision_rate",  "Rate",            "su_collision_curve", "SU Collision Rate")
    _save("delay_curve",        "Delay (slots)",   "avg_delay_curve",    "Avg Packet Delay")

    # Backlog (RL)
    for m in metrics_list:
        if m["mode"] == "RL":
            plt.figure()
            plt.plot(m["backlog_curve"])
            plt.title("Queue Backlog [RL]"); plt.xlabel("Step"); plt.ylabel("Packets")
            plt.grid(True); plt.tight_layout(); plt.savefig("backlog_curve.png"); plt.close()
            break

    # PU heatmap (RL)
    for m in metrics_list:
        if m["mode"] == "RL":
            plt.figure(figsize=(14, 5))
            plt.imshow(m["pu_heatmap"], aspect="auto", interpolation="nearest", cmap="viridis")
            plt.title("PU Occupancy Heatmap (time × channel) [RL]")
            plt.xlabel("Channel"); plt.ylabel("Time step")
            plt.colorbar(label="PU state (0=free, 1=busy)")
            plt.tight_layout(); plt.savefig("pu_heatmap.png"); plt.close()
            break

    print("\nPlots saved to current directory.")


# =========================
# MAIN
# =========================
def main():
    print(f"Device: {device} | Channels={cfg.n_channels} | SUs={cfg.n_su}")
    print(f"Mode: Multi-Agent IQL  |  State dim: {STATE_DIM}  |  "
          f"Action masking: {cfg.use_action_masking}")

    
    shared_cnn = None
    if cfg.use_cnn_sensing:
        print("\nTraining shared CNN spectrum sensor (once for all modes)…")
        rng_cnn = np.random.default_rng(cfg.seed)
        shared_cnn, _ = train_cnn_sensing(cfg, rng_cnn)

    results = []

    if cfg.use_rl:
        results.append(run_once(cfg, "RL", pretrained_cnn=shared_cnn))

    if cfg.run_random_baseline:
        results.append(run_once(dataclasses.replace(cfg, use_rl=False),
                                "RANDOM", pretrained_cnn=shared_cnn))

    if cfg.run_greedy_baseline:
        results.append(run_once(dataclasses.replace(cfg, use_rl=False),
                                "GREEDY", pretrained_cnn=shared_cnn))

    plot_results(results)


if __name__ == "__main__":
    main()

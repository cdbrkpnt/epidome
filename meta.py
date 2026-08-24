"""
Meta-cognition: a small model that reads the system's own alpha trajectory,
resonance trace, and temperature, and produces a running "stream of
consciousness" commentary about its own cognitive state.

Honest scope note: there is no corpus of real human-authored commentary to
train an open-vocabulary generator on, and this environment has no access to
a larger LLM to synthesize one. So MetaCognitionLayer is a genuinely trained
model -- a small Transformer encoder (2 layers, 128 dim, per the spec) -- but
it is trained as a multi-head CLASSIFIER over rule-derived synthetic labels
(dominant episode, saddle/not, exploring/focused, resonance-triggered/not),
not as a free-form text decoder. At inference the predicted labels are
composed into a natural-language sentence via a template, mirroring the
target example ("I began in legal mode... a saddle state... My temperature
is 1.1, indicating exploration..."). This is template-composed language
selected by a trained model, not open-ended generation from a trained LM.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional


def _rule_labels(alphas: torch.Tensor, per_episode_resonance: torch.Tensor,
                  prev_resonance: Optional[torch.Tensor], temperature: float) -> Dict[str, int]:
    """The same rules a human observer would apply, used both to label
    synthetic training data and (for evaluation only) to sanity-check the
    trained model's predictions against ground truth."""
    dominant_idx = int(torch.argmax(alphas).item())
    sorted_res, _ = torch.sort(per_episode_resonance, descending=True)
    is_saddle = int(sorted_res.numel() > 1 and sorted_res[0] > 0.3 and sorted_res[1] > 0.3)
    exploring = int(temperature > 0.8)
    triggered = 0
    if prev_resonance is not None:
        non_dominant = torch.cat([per_episode_resonance[:dominant_idx], per_episode_resonance[dominant_idx + 1:]])
        non_dominant_prev = torch.cat([prev_resonance[:dominant_idx], prev_resonance[dominant_idx + 1:]])
        if non_dominant.numel() > 0 and (non_dominant - non_dominant_prev).max() > 0.1:
            triggered = 1
    return {"dominant": dominant_idx, "saddle": is_saddle, "exploring": exploring, "triggered": triggered}


def generate_synthetic_dataset(num_episodes: int, num_samples: int = 2000, seq_len: int = 8,
                                seed: Optional[int] = None):
    """Random plausible (alphas, resonance, temperature) trajectories, each
    seq_len steps long, with rule-derived labels for the final step. Used to
    train MetaCognitionLayer since no real commentary corpus exists."""
    if seed is not None:
        torch.manual_seed(seed)
    feature_dim = 2 * num_episodes + 1
    X = torch.zeros(num_samples, seq_len, feature_dim)
    y = {"dominant": [], "saddle": [], "exploring": [], "triggered": []}

    for i in range(num_samples):
        alphas = F.softmax(torch.randn(num_episodes) * 2, dim=-1)
        resonance = torch.rand(num_episodes)
        resonance_before_last_step = None
        for t in range(seq_len):
            # random walk: alphas drift, resonance jitters, temperature varies
            resonance_before_this_step = resonance.clone()
            alphas = F.softmax(torch.log(alphas.clamp_min(1e-6)) + torch.randn(num_episodes) * 0.5, dim=-1)
            resonance = (resonance + torch.randn(num_episodes) * 0.15).clamp(0.0, 1.0)
            temperature = float(torch.empty(1).uniform_(0.1, 2.0))
            X[i, t, :num_episodes] = alphas
            X[i, t, num_episodes:2 * num_episodes] = resonance
            X[i, t, -1] = temperature
            if t == seq_len - 1:
                resonance_before_last_step = resonance_before_this_step

        labels = _rule_labels(alphas, resonance, resonance_before_last_step, temperature)
        for k, v in labels.items():
            y[k].append(v)

    y = {k: torch.tensor(v, dtype=torch.long) for k, v in y.items()}
    return X, y


class MetaCognitionLayer(nn.Module):
    """2-layer, 128-dim Transformer encoder over a short window of
    (alphas, resonance, temperature) history, with four classification
    heads whose predictions are composed into commentary text."""

    def __init__(self, num_episodes: int, d_model: int = 128, seq_len: int = 8):
        super().__init__()
        self.num_episodes = num_episodes
        self.d_model = d_model
        self.seq_len = seq_len
        feature_dim = 2 * num_episodes + 1
        self.input_proj = nn.Linear(feature_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=256,
                                                     batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.dominant_head = nn.Linear(d_model, num_episodes)
        self.saddle_head = nn.Linear(d_model, 2)
        self.exploring_head = nn.Linear(d_model, 2)
        self.triggered_head = nn.Linear(d_model, 2)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x: (batch, seq_len, feature_dim) -> dict of per-head logits."""
        h = self.input_proj(x) + self.pos_embed.unsqueeze(0)
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return {
            "dominant": self.dominant_head(pooled),
            "saddle": self.saddle_head(pooled),
            "exploring": self.exploring_head(pooled),
            "triggered": self.triggered_head(pooled),
        }

    def train_on_synthetic(self, num_episodes_check: Optional[int] = None, num_samples: int = 2000,
                            num_epochs: int = 30, lr: float = 1e-3, batch_size: int = 64,
                            device: str = "cpu", seed: Optional[int] = None):
        """Trains all four heads jointly via supervised cross-entropy on a
        freshly-generated synthetic dataset (see module docstring for why
        synthetic: no real commentary corpus exists to train on)."""
        if num_episodes_check is not None and num_episodes_check != self.num_episodes:
            raise ValueError(f"num_episodes mismatch: layer built for {self.num_episodes}, "
                              f"dataset requested for {num_episodes_check}")
        X, y = generate_synthetic_dataset(self.num_episodes, num_samples=num_samples,
                                           seq_len=self.seq_len, seed=seed)
        X = X.to(device)
        y = {k: v.to(device) for k, v in y.items()}
        self.to(device)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        n = X.shape[0]
        for epoch in range(num_epochs):
            perm = torch.randperm(n)
            total_loss = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                logits = self.forward(X[idx])
                loss = sum(F.cross_entropy(logits[k], y[k][idx]) for k in logits)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(idx)
            if (epoch + 1) % 5 == 0:
                accs = {k: (logits[k].argmax(-1) == y[k][idx]).float().mean().item() for k in logits}
                print(f"  MetaCognition epoch {epoch+1}/{num_epochs} | loss={total_loss/n:.4f} | "
                      f"last-batch acc: {accs}")
        self.eval()

    @torch.no_grad()
    def comment(self, feature_history: torch.Tensor, episode_names: List[str],
                temperature_now: float) -> str:
        """feature_history: (seq_len, feature_dim) -- the same feature
        layout as generate_synthetic_dataset (alphas, resonance,
        temperature per step), most recent step last. Pads/truncates to
        self.seq_len if needed. Returns a composed commentary sentence."""
        device = next(self.parameters()).device
        seq = feature_history.to(device)
        if seq.shape[0] < self.seq_len:
            pad = seq[0:1].repeat(self.seq_len - seq.shape[0], 1)
            seq = torch.cat([pad, seq], dim=0)
        elif seq.shape[0] > self.seq_len:
            seq = seq[-self.seq_len:]

        logits = self.forward(seq.unsqueeze(0))
        dominant_idx = int(logits["dominant"].argmax(-1).item())
        is_saddle = bool(logits["saddle"].argmax(-1).item())
        exploring = bool(logits["exploring"].argmax(-1).item())
        triggered = bool(logits["triggered"].argmax(-1).item())

        last_alphas = seq[-1, :self.num_episodes]
        alpha_val = float(last_alphas[dominant_idx])
        dominant = episode_names[dominant_idx]

        others = [i for i in range(self.num_episodes) if i != dominant_idx]
        other = episode_names[others[0]] if others else dominant

        sentence = f"I began in {dominant} mode (alpha={alpha_val:.2f})"
        if triggered:
            sentence += f", but a shift in the current token triggered {other} resonance"
        if is_saddle:
            sentence += f". I am now in a saddle state between {dominant} and {other}"
        sentence += f". My temperature is {temperature_now:.2f}, indicating {'exploration' if exploring else 'a focused, confident state'}."
        if is_saddle:
            sentence += f" The next token will likely be a {dominant} term applied to a {other} concept."
        else:
            sentence += f" The next token will likely be a {dominant} term."
        return sentence


@torch.no_grad()
def live_feature_step(system, generated: torch.Tensor, alphas: List[float], temperature: float) -> torch.Tensor:
    """Builds one feature-history row (alphas, mean per-episode resonance,
    temperature) from a live EpisodicMemorySystem generation state -- the
    same layout MetaCognitionLayer.comment() expects, so commentary can be
    generated alongside a real generation loop (e.g. next to
    generate_with_controller's per-step alphas/temperature)."""
    resonance = system._resonance_features(generated)
    num_episodes = len(system.episodes_metadata)
    per_episode = resonance.view(num_episodes, system.num_modes).mean(dim=-1)
    alphas_t = torch.tensor(alphas, dtype=torch.float32, device=per_episode.device)
    return torch.cat([alphas_t, per_episode, torch.tensor([temperature], device=per_episode.device)])

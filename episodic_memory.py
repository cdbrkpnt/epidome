import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


class EpisodicMode(nn.Module):
    """One processing mode: low-rank weight delta + resonance key."""
    def __init__(self, hidden_dim: int, rank: int = 16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.lora_A = nn.Parameter(torch.randn(hidden_dim, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, hidden_dim))
        self.register_buffer('resonance_key', torch.zeros(hidden_dim))
        self.register_buffer('key_norm', torch.tensor(1.0))

    def set_resonance_key(self, hidden_states: torch.Tensor):
        """hidden_states: (seq_len, hidden_dim)"""
        self.resonance_key = hidden_states.mean(dim=0).detach().to(self.lora_A.device)
        self.key_norm = self.resonance_key.norm().clamp_min(1e-6)

    def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
        """h: (batch, seq, hidden_dim) -> delta: (batch, seq, hidden_dim)"""
        return h @ self.lora_A.to(h.device) @ self.lora_B.to(h.device)

    def compute_resonance(self, h: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """h: (batch, seq, hidden_dim) -> scores: (batch, seq)"""
        h_norm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        key_normed = self.resonance_key.to(h.device) / self.key_norm.to(h.device)
        cosine_sim = (h / h_norm) @ key_normed
        # cosine_sim is already (batch, seq): matmul against the 1D key_normed
        # contracts the hidden dim without leaving a trailing singleton, so no
        # squeeze is needed (and squeezing here would wrongly drop seq when seq==1).
        return cosine_sim / temperature


class EpisodicLayer(nn.Module):
    """Wraps a base transformer MLP. Adds resonance-gated episodic deltas."""
    def __init__(self, base_layer: nn.Module, hidden_dim: int, num_modes: int = 8, rank: int = 16):
        super().__init__()
        self.base_layer = base_layer      # Original MLP (frozen)
        self.hidden_dim = hidden_dim
        self.num_modes_per_episode = num_modes
        self.rank = rank
        self.episodes: List[Tuple[nn.ModuleList, float]] = []
        self.use_episodes = True
        self.register_buffer('alphas', torch.tensor([1.0]))

    def add_episode(self) -> int:
        """Allocates a new episode slot and returns its index."""
        device = next(self.parameters()).device
        modes = nn.ModuleList([
            EpisodicMode(self.hidden_dim, self.rank).to(device) for _ in range(self.num_modes_per_episode)
        ])
        self.episodes.append((modes, 1.0))
        self.alphas = torch.cat([self.alphas, torch.tensor([0.0]).to(device)])
        return len(self.episodes) - 1

    def set_alphas(self, alphas: List[float]):
        """Sets the blending coefficients for each episode."""
        if len(alphas) != len(self.episodes):
            raise ValueError(f"Expected {len(self.episodes)} alphas, got {len(alphas)}")
        self.alphas = torch.tensor(alphas, dtype=torch.float32).to(self.alphas.device)

    def compute_all_resonances(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Resonance scores for every episode/mode, independent of alpha gating.
        hidden_states: (batch, seq, hidden_dim) -> (batch, seq, num_episodes, num_modes)
        """
        if not self.episodes:
            return hidden_states.new_zeros(hidden_states.shape[0], hidden_states.shape[1], 0, 0)
        per_episode = [
            torch.stack([mode.compute_resonance(hidden_states) for mode in modes_list], dim=-1)
            for modes_list, _ in self.episodes
        ]
        return torch.stack(per_episode, dim=-2)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """Applies episodic modes based on resonance and current alphas.
        **kwargs is swallowed for transformer block compatibility.
        """
        output = self.base_layer(hidden_states)
        if not self.use_episodes or not self.episodes:
            return output

        total_delta = torch.zeros_like(hidden_states)
        for i, (modes_list, _) in enumerate(self.episodes):
            if self.alphas[i] == 0:
                continue
            # Compute resonance for each mode: list of (batch, seq)
            resonances = torch.stack([mode.compute_resonance(hidden_states) for mode in modes_list], dim=-1)
            # (batch, seq, num_modes)
            mode_weights = F.softmax(resonances, dim=-1).unsqueeze(-1)
            # (batch, seq, num_modes, 1)
            deltas = torch.stack([mode.compute_delta(hidden_states) for mode in modes_list], dim=-2)
            # (batch, seq, num_modes, hidden_dim)
            episode_delta = (mode_weights * deltas).sum(dim=-2)
            # (batch, seq, hidden_dim)
            total_delta += self.alphas[i] * episode_delta

        return output + total_delta


class SaddleController(nn.Module):
    """Policy network that dynamically modulates episode alphas and sampling
    temperature during generation, seeking 'saddle' states: configurations
    where multiple episodes resonate simultaneously while output stays coherent.

    Input features: resonance scores for every (episode, mode) pair at the
    current position, the rolling next-token perplexity, and the currently
    active alphas. Output: a new alpha distribution over episodes (softmax)
    and a sampling temperature (clamped to [0.1, 2.0]).
    """
    def __init__(self, num_episodes: int, num_modes: int, hidden_dim: int = 64):
        super().__init__()
        self.num_episodes = num_episodes
        self.num_modes = num_modes
        in_dim = num_episodes * num_modes + 1 + num_episodes
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.alpha_head = nn.Linear(hidden_dim, num_episodes)
        self.temp_head = nn.Linear(hidden_dim, 1)
        # Learned exploration noise (used only when sampling stochastically during training)
        self.log_std = nn.Parameter(torch.full((num_episodes + 1,), -1.0))

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """features: (in_dim,) -> (alpha_logits: (num_episodes,), temp_raw: scalar)"""
        h = self.net(features)
        return self.alpha_head(h), self.temp_head(h).squeeze(-1)

    def act(self, features: torch.Tensor, stochastic: bool = False):
        """Returns (alphas, temperature, log_prob). log_prob is None unless stochastic."""
        alpha_logits, temp_raw = self.forward(features)
        raw = torch.cat([alpha_logits, temp_raw.unsqueeze(0)], dim=0)

        log_prob = None
        if stochastic:
            std = self.log_std.exp().clamp_min(1e-3)
            dist = torch.distributions.Normal(raw, std)
            sample = dist.sample()
            log_prob = dist.log_prob(sample).sum()
            raw = sample

        alpha_logits, temp_raw = raw[:self.num_episodes], raw[self.num_episodes]
        alphas = F.softmax(alpha_logits, dim=-1)
        temperature = 0.1 + 1.9 * torch.sigmoid(temp_raw)
        return alphas, temperature, log_prob


class EpisodicMemorySystem(nn.Module):
    def __init__(self, base_model: nn.Module, layer_indices: List[int],
                 hidden_dim: int, num_modes: int = 8, rank: int = 16):
        super().__init__()
        self.base_model = base_model
        self.layer_indices = layer_indices
        self.hidden_dim = hidden_dim
        self.num_modes = num_modes
        self.rank = rank
        self.episodic_layers = nn.ModuleDict()
        self.episodes_metadata = []
        self.controller: Optional["SaddleController"] = None
        self._attach_episodic_layers()

    def _attach_episodic_layers(self):
        for idx in self.layer_indices:
            base_mlp = self.base_model.transformer.h[idx].mlp
            episodic_layer = EpisodicLayer(base_mlp, self.hidden_dim, self.num_modes, self.rank)
            self.episodic_layers[str(idx)] = episodic_layer
            self.base_model.transformer.h[idx].mlp = episodic_layer
        # Freeze base, unfreeze episodic
        for param in self.base_model.parameters():
            param.requires_grad = False
        for param in self.episodic_layers.parameters():
            param.requires_grad = True

    def encode_episode(self, episode_tokens: torch.Tensor, name: str = "") -> int:
        """Encodes a new episode and returns its index."""
        # Add episode slots
        episode_idx = -1
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            current_idx = layer.add_episode()
            if episode_idx == -1:
                episode_idx = current_idx
            elif episode_idx != current_idx:
                raise ValueError("Mismatched episode indices across layers.")

        # Capture hidden states using forward hooks on the episodic layers
        hidden_traces = {str(idx): [] for idx in self.layer_indices}

        def make_hook(idx):
            def hook(module, inp, out):
                h = inp[0].detach().clone()
                hidden_traces[str(idx)].append(h)
            return hook

        hooks = []
        for idx in self.layer_indices:
            h = self.episodic_layers[str(idx)].register_forward_hook(make_hook(idx))
            hooks.append(h)

        device = next(self.parameters()).device
        with torch.no_grad():
            _ = self.base_model(episode_tokens.unsqueeze(0).to(device))

        for h in hooks:
            h.remove()

        # Set resonance keys for each mode using K-MEANS CLUSTERING
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            # Concatenate across batch: (batch, seq, hidden) -> (seq, hidden)
            hiddens = torch.cat(hidden_traces[str(idx)], dim=1).squeeze(0)
            modes, _ = layer.episodes[episode_idx]

            if hiddens.shape[0] >= len(modes):
                # K-means clustering
                indices = torch.randperm(hiddens.shape[0], device=hiddens.device)[:len(modes)]
                centroids = hiddens[indices].clone()

                for _ in range(15):
                    distances = torch.cdist(hiddens, centroids)  # (seq, num_modes)
                    labels = distances.argmin(dim=1)  # (seq,)
                    for k in range(len(modes)):
                        mask = labels == k
                        if mask.sum() > 0:
                            centroids[k] = hiddens[mask].mean(dim=0)

                for k, mode in enumerate(modes):
                    mask = labels == k
                    if mask.sum() > 0:
                        mode.set_resonance_key(hiddens[mask])
            else:
                # Fallback: equal chunks if too few tokens
                chunk_size = max(1, hiddens.shape[0] // len(modes))
                for m_idx, mode in enumerate(modes):
                    start = m_idx * chunk_size
                    end = (m_idx + 1) * chunk_size if m_idx < len(modes) - 1 else hiddens.shape[0]
                    if start < hiddens.shape[0]:
                        mode.set_resonance_key(hiddens[start:end])

        self.episodes_metadata.append({'idx': episode_idx, 'name': name})
        return episode_idx

    def train_episode(self, episode_tokens: torch.Tensor, episode_idx: int,
                      num_epochs: int = 80, lr: float = 1e-3, device: str = "cuda"):
        """Fine-tunes LoRA weights for a specific episode."""
        episode_tokens = episode_tokens.to(device)

        # Collect trainable LoRA params for this episode only
        trainable = []
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            for mode in layer.episodes[episode_idx][0]:
                trainable.extend([mode.lora_A, mode.lora_B])

        if not trainable:
            raise ValueError(f"Invalid episode index {episode_idx}")

        optimizer = torch.optim.Adam(trainable, lr=lr)

        # Isolate this episode
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            alphas = [0.0] * len(layer.episodes)
            if episode_idx < len(alphas):
                alphas[episode_idx] = 1.0
            layer.set_alphas(alphas)

        self.train()
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            input_ids = episode_tokens[:-1]
            targets = episode_tokens[1:]
            outputs = self.base_model(input_ids.unsqueeze(0))
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            logits = logits[0]
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            if (epoch + 1) % 10 == 0:
                print(f"  Ep {epoch+1}/{num_epochs} | Loss: {loss.item():.4f}")
        self.eval()

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 50,
                 temperature: float = 1.0, alphas: Optional[List[float]] = None) -> torch.Tensor:
        """Autoregressive generation with manual episode blending."""
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)

        if alphas is not None:
            for idx in self.layer_indices:
                self.episodic_layers[str(idx)].set_alphas(alphas)

        generated = input_ids.clone()
        for _ in range(max_new_tokens):
            outputs = self.base_model(generated.unsqueeze(0))
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            next_logits = logits[0, -1, :] / temperature
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=0)
        return generated

    def attach_controller(self, hidden_dim: int = 64) -> "SaddleController":
        """Creates and attaches a SaddleController sized to the currently
        encoded episodes. Call after encode_episode() for all episodes."""
        num_episodes = len(self.episodes_metadata)
        if num_episodes < 2:
            raise ValueError("Encode at least 2 episodes before attaching a controller.")
        device = next(self.parameters()).device
        self.controller = SaddleController(num_episodes, self.num_modes, hidden_dim).to(device)
        return self.controller

    def _resonance_features(self, generated: torch.Tensor) -> torch.Tensor:
        """Runs one forward pass and harvests per-(episode, mode) resonance at
        the last token position, averaged across episodic layers. Resonance is
        computed independent of the current alpha gating, since hooks observe
        the raw input to each EpisodicLayer before any gating is applied.
        """
        device = next(self.parameters()).device
        captured = {}

        def make_hook(idx):
            def hook(module, inp, out):
                h_last = inp[0][:, -1:, :]  # (batch, 1, hidden)
                res = module.compute_all_resonances(h_last)  # (batch, 1, num_episodes, num_modes)
                captured[idx] = res[0, 0]  # (num_episodes, num_modes)
            return hook

        hooks = []
        for idx in self.layer_indices:
            hooks.append(self.episodic_layers[str(idx)].register_forward_hook(make_hook(idx)))

        with torch.no_grad():
            _ = self.base_model(generated.unsqueeze(0).to(device))

        for h in hooks:
            h.remove()

        stacked = torch.stack(list(captured.values()), dim=0)  # (num_layers, num_episodes, num_modes)
        return stacked.mean(dim=0).flatten()  # (num_episodes * num_modes,)

    @torch.no_grad()
    def generate_with_controller(self, input_ids: torch.Tensor, max_new_tokens: int = 40,
                                  deterministic: bool = True, ppl_momentum: float = 0.9) -> Tuple[torch.Tensor, dict]:
        """Autoregressive generation where the SaddleController chooses alphas
        and temperature at every step, seeking coherent multi-episode blends."""
        if self.controller is None:
            raise ValueError("Call attach_controller() first.")
        device = next(self.parameters()).device
        for idx in self.layer_indices:
            self.episodic_layers[str(idx)].use_episodes = True

        generated = input_ids.to(device).clone()
        num_episodes = len(self.episodes_metadata)
        alphas = torch.full((num_episodes,), 1.0 / num_episodes, device=device)
        rolling_nll = torch.tensor(2.0, device=device)
        history = {"alphas": [], "temperature": []}

        for _ in range(max_new_tokens):
            resonance = self._resonance_features(generated)
            features = torch.cat([resonance, rolling_nll.unsqueeze(0), alphas])
            new_alphas, temperature, _ = self.controller.act(features, stochastic=not deterministic)
            alphas = new_alphas
            temperature_val = float(temperature)

            for idx in self.layer_indices:
                self.episodic_layers[str(idx)].set_alphas(alphas.tolist())

            outputs = self.base_model(generated.unsqueeze(0))
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            next_logits = logits[0, -1, :] / temperature_val
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            token_nll = -torch.log(probs[next_token] + 1e-9).squeeze()
            rolling_nll = ppl_momentum * rolling_nll + (1 - ppl_momentum) * token_nll

            generated = torch.cat([generated, next_token], dim=0)
            history["alphas"].append([round(a, 3) for a in alphas.tolist()])
            history["temperature"].append(round(temperature_val, 3))

        return generated, history

    def train_controller(self, prompt_ids: torch.Tensor, num_rollouts: int = 150,
                          rollout_len: int = 12, lr: float = 5e-3, entropy_lambda: float = 0.05,
                          ppl_momentum: float = 0.9, device: str = "cuda"):
        """REINFORCE training of the SaddleController.

        Each rollout samples a short generation trajectory while the controller
        stochastically picks alphas/temperature at every step. Reward is the
        negative rollout perplexity plus an entropy bonus over the chosen alpha
        distribution, encouraging saddle points (multiple episodes engaged)
        rather than collapsing onto a single episode.
        """
        if self.controller is None:
            raise ValueError("Call attach_controller() first.")
        for idx in self.layer_indices:
            self.episodic_layers[str(idx)].use_episodes = True

        optimizer = torch.optim.Adam(self.controller.parameters(), lr=lr)
        num_episodes = len(self.episodes_metadata)
        baseline = 0.0
        prompt_ids = prompt_ids.to(device)

        for rollout in range(num_rollouts):
            generated = prompt_ids.clone()
            alphas = torch.full((num_episodes,), 1.0 / num_episodes, device=device)
            rolling_nll = torch.tensor(2.0, device=device)
            log_probs, entropies, nlls = [], [], []

            for _ in range(rollout_len):
                resonance = self._resonance_features(generated)
                features = torch.cat([resonance, rolling_nll.unsqueeze(0), alphas]).detach()
                new_alphas, temperature, log_prob = self.controller.act(features, stochastic=True)
                alphas = new_alphas.detach()
                entropies.append(-(alphas * (alphas + 1e-9).log()).sum())

                for idx in self.layer_indices:
                    self.episodic_layers[str(idx)].set_alphas(alphas.tolist())

                with torch.no_grad():
                    outputs = self.base_model(generated.unsqueeze(0))
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                next_logits = logits[0, -1, :] / float(temperature.detach())
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                token_nll = -torch.log(probs[next_token] + 1e-9).squeeze().detach()
                rolling_nll = ppl_momentum * rolling_nll + (1 - ppl_momentum) * token_nll

                generated = torch.cat([generated, next_token], dim=0)
                log_probs.append(log_prob)
                nlls.append(token_nll)

            perplexity = torch.exp(torch.stack(nlls).mean())
            mean_entropy = torch.stack(entropies).mean()
            reward = (-perplexity + entropy_lambda * mean_entropy).item()

            advantage = reward - baseline
            baseline = 0.9 * baseline + 0.1 * reward

            policy_loss = -torch.stack(log_probs).sum() * advantage

            optimizer.zero_grad()
            policy_loss.backward()
            optimizer.step()

            if (rollout + 1) % 10 == 0:
                print(f"  Rollout {rollout+1}/{num_rollouts} | reward={reward:.4f} "
                      f"ppl={perplexity.item():.3f} entropy={mean_entropy.item():.3f}")

        self.controller.eval()

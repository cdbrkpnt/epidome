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
        return cosine_sim.squeeze(-1) / temperature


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

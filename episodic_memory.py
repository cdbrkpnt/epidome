import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


class EpisodicMode(nn.Module):
    """
    One processing mode: a low-rank weight delta + a resonance key.
    """
    def __init__(self, hidden_dim: int, rank: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rank = rank

        # LoRA: W + A@B
        self.lora_A = nn.Parameter(torch.randn(hidden_dim, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, hidden_dim))

        # Resonance key: fixed after encoding (no grad)
        self.register_buffer('resonance_key', torch.zeros(hidden_dim))
        self.register_buffer('key_norm', torch.tensor(1.0))

    def set_resonance_key(self, hidden_states: torch.Tensor):
        """hidden_states: (seq_len, hidden_dim)"""
        self.resonance_key = hidden_states.mean(dim=0).detach()
        self.key_norm = self.resonance_key.norm().clamp_min(1e-6)

    def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
        """h: (batch, seq, hidden_dim) -> delta: (batch, seq, hidden_dim)"""
        return h @ self.lora_A @ self.lora_B

    def compute_resonance(self, h: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """h: (batch, seq, hidden_dim) -> scores: (batch, seq)"""
        h_norm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        key_normed = self.resonance_key.to(h.device) / self.key_norm.to(h.device)
        cosine_sim = (h / h_norm) @ key_normed
        return cosine_sim.squeeze(-1) / temperature


class EpisodicLayer(nn.Module):
    """
    Wraps a base transformer MLP. Adds resonance-gated episodic deltas.
    """
    def __init__(self, base_layer: nn.Module, hidden_dim: int, num_modes: int = 8, rank: int = 4):
        super().__init__()
        self.base_layer = base_layer      # Original MLP (frozen)
        self.hidden_dim = hidden_dim
        self.num_modes_per_episode = num_modes
        self.rank = rank

        # List of (modes_modulelist, alpha_weight)
        self.episodes: List[Tuple[nn.ModuleList, float]] = []
        self.use_episodes = True

    def add_episode(self, modes: nn.ModuleList, alpha: float = 1.0):
        self.episodes.append((modes, alpha))

    def clear_episodes(self):
        self.episodes = []

    def set_alphas(self, alphas: List[float]):
        new_eps = []
        for i, (modes, _) in enumerate(self.episodes):
            a = alphas[i] if i < len(alphas) else 0.0
            new_eps.append((modes, a))
        self.episodes = new_eps

    def forward(self, hidden_states: torch.Tensor, temperature: float = 1.0):
        # Always run base layer (frozen)
        base_out = self.base_layer(hidden_states)

        if not self.use_episodes or len(self.episodes) == 0:
            return base_out

        all_deltas = []
        for modes, alpha in self.episodes:
            if alpha == 0.0:
                continue

            # Compute resonance and delta for every mode in this episode
            res_list, delta_list = [], []
            for mode in modes:
                res_list.append(mode.compute_resonance(hidden_states, temperature))
                delta_list.append(mode.compute_delta(hidden_states))

            # Stack: (num_modes, batch, seq) and (num_modes, batch, seq, hidden_dim)
            resonances = torch.stack(res_list, dim=0)
            deltas = torch.stack(delta_list, dim=0)

            # Softmax over modes -> (num_modes, batch, seq, 1)
            mode_weights = F.softmax(resonances, dim=0).unsqueeze(-1)

            # Blend deltas for this episode
            episode_delta = (mode_weights * deltas).sum(dim=0)  # (batch, seq, hidden_dim)
            all_deltas.append(alpha * episode_delta)

        total_delta = sum(all_deltas) if all_deltas else 0
        return base_out + total_delta


class EpisodicMemorySystem(nn.Module):
    """
    Injects episodic layers into a frozen base transformer.
    """
    def __init__(self, base_model: nn.Module, layer_indices: List[int], 
                 hidden_dim: int, num_modes: int = 8, rank: int = 4):
        super().__init__()
        self.base_model = base_model
        self.hidden_dim = hidden_dim
        self.layer_indices = layer_indices

        # Freeze base permanently
        for param in self.base_model.parameters():
            param.requires_grad = False

        self.episodic_layers = nn.ModuleDict()

        # Detect architecture
        if hasattr(base_model, 'transformer') and hasattr(base_model.transformer, 'h'):
            layers = base_model.transformer.h          # GPT-2 style
        elif hasattr(base_model, 'model') and hasattr(base_model.model, 'layers'):
            layers = base_model.model.layers           # LLaMA style
        else:
            raise ValueError("Unsupported model architecture")

        # Inject episodic wrappers into MLP slots
        for idx in layer_indices:
            base_mlp = layers[idx].mlp
            e_layer = EpisodicLayer(base_mlp, hidden_dim, num_modes, rank)
            self.episodic_layers[str(idx)] = e_layer
            layers[idx].mlp = e_layer

    def encode_episode(self, episode_tokens: torch.Tensor) -> int:
        """
        1. Run episode through frozen base model.
        2. Capture pre-MLP hidden states.
        3. Cluster into modes.
        4. Attach to episodic layers.
        Returns episode index.
        """
        # Disable episodic perturbations so we see pure base behavior
        for idx in self.layer_indices:
            self.episodic_layers[str(idx)].use_episodes = False

        hidden_traces = {str(idx): [] for idx in self.layer_indices}

        def make_hook(idx):
            def hook(module, inp, out):
                h = inp[0].detach().cpu().clone()
                hidden_traces[str(idx)].append(h)
            return hook

        hooks = []
        for idx in self.layer_indices:
            h = self.episodic_layers[str(idx)].base_layer.register_forward_hook(make_hook(idx))
            hooks.append(h)

        with torch.no_grad():
            _ = self.base_model(episode_tokens.unsqueeze(0))

        for h in hooks:
            h.remove()

        # Re-enable
        for idx in self.layer_indices:
            self.episodic_layers[str(idx)].use_episodes = True

        # Create modes per layer
        for idx in self.layer_indices:
            hiddens = torch.cat(hidden_traces[str(idx)], dim=1).squeeze(0)
            modes = self._create_modes(hiddens, self.episodic_layers[str(idx)].num_modes_per_episode)
            self.episodic_layers[str(idx)].add_episode(modes, alpha=1.0)

        return len(self.episodic_layers[str(self.layer_indices[0])].episodes) - 1

    def _create_modes(self, hiddens: torch.Tensor, num_modes: int) -> nn.ModuleList:
        """K-means clustering + mode initialization."""
        seq_len = hiddens.shape[0]
        indices = torch.randperm(seq_len)[:num_modes]
        centroids = hiddens[indices].clone()

        for _ in range(10):
            distances = torch.cdist(hiddens, centroids)
            labels = distances.argmin(dim=1)
            for k in range(num_modes):
                mask = labels == k
                if mask.sum() > 0:
                    centroids[k] = hiddens[mask].mean(dim=0)

        modes = nn.ModuleList()
        for k in range(num_modes):
            mode = EpisodicMode(self.hidden_dim, self.episodic_layers[str(self.layer_indices[0])].rank)
            mask = labels == k
            if mask.sum() > 0:
                mode.set_resonance_key(hiddens[mask])
            modes.append(mode)
        return modes

    def train_episode(self, episode_tokens: torch.Tensor, episode_idx: int,
                      num_epochs: int = 40, lr: float = 5e-4, device: str = "cuda"):
        """
        Train only the LoRA parameters for one episode via next-token CE loss.
        """
        episode_tokens = episode_tokens.to(device)

        # Collect trainable LoRA params for this episode only
        trainable = []
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            if episode_idx < len(layer.episodes):
                modes, _ = layer.episodes[episode_idx]
                for mode in modes:
                    trainable.extend([mode.lora_A, mode.lora_B])

        if not trainable:
            raise ValueError(f"Episode index {episode_idx} invalid")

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
                 temperature: float = 1.0, alphas: Optional[List[float]] = None,
                 device: str = "cuda") -> torch.Tensor:
        """Autoregressive generation with manual episode blending."""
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

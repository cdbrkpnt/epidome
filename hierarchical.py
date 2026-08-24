"""
Hierarchical Memory: episodes within episodes, scenes within scenes.

Built as a thin wrapper around EpisodicMemorySystem rather than a new
tensor architecture: each "scene" is just a regular flat episode slot in
the underlying system (encoded/trained the normal way via
encode_episode/train_episode, unchanged), grouped under a named parent
"hierarchical episode" ('trial'). Blending is composed: the alpha actually
applied to a given flat episode slot is

    flat_alpha = episode_alpha[episode_name] * scene_alpha[episode_name][scene_name]

This lets generation (or a HierarchicalController) operate at two levels --
which trial, which scene within it -- while reusing all of the existing
resonance-gated LoRA machinery completely unchanged. E.g. a "trial" episode
with scenes "opening_statement" (formal, procedural), "cross_examination"
(adversarial), and "verdict" (declarative, final) can be generated as a
narrative that drifts scene-to-scene within one hierarchical episode via
generate_drift(), or blended via generate() with explicit episode/scene
alpha dicts.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class EpisodicScene:
    """A leaf scene within a hierarchical episode: a name plus the flat
    episode index it maps to in the underlying EpisodicMemorySystem."""
    def __init__(self, name: str, flat_idx: int):
        self.name = name
        self.flat_idx = flat_idx


class EpisodicEpisode:
    """A named hierarchical episode ('trial') containing an ordered
    collection of scenes ('opening_statement', 'cross_examination',
    'verdict', ...), each backed by its own flat episode slot (and hence
    its own 4-8 mode LoRA bank) in the underlying system."""
    def __init__(self, name: str):
        self.name = name
        self.scenes: Dict[str, EpisodicScene] = {}

    def add_scene(self, name: str, flat_idx: int):
        self.scenes[name] = EpisodicScene(name, flat_idx)

    @property
    def scene_names(self) -> List[str]:
        return list(self.scenes.keys())


class HierarchicalEpisodicSystem:
    """Wraps an EpisodicMemorySystem, grouping its flat episode slots into
    named hierarchical episodes made of named scenes."""

    def __init__(self, system):
        self.system = system
        self.episodes: Dict[str, EpisodicEpisode] = {}

    def add_hierarchical_episode(self, name: str, scenes: Dict[str, str], tokenizer,
                                  num_epochs: int = 80, lr: float = 1e-3,
                                  device: str = "cuda") -> "EpisodicEpisode":
        """Encodes and trains one flat episode per scene, groups them under
        `name`. `scenes` maps scene_name -> training text for that scene."""
        episode = EpisodicEpisode(name)
        for scene_name, text in scenes.items():
            tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
            flat_idx = self.system.encode_episode(tokens, name=f"{name}/{scene_name}")
            self.system.train_episode(tokens, flat_idx, num_epochs=num_epochs, lr=lr, device=device)
            episode.add_scene(scene_name, flat_idx)
        self.episodes[name] = episode
        return episode

    def _composed_alphas(self, episode_alphas: Dict[str, float],
                          scene_alphas: Dict[str, Dict[str, float]]) -> List[float]:
        """flat_alpha[i] = episode_alpha[episode] * scene_alpha[episode][scene]
        for whichever (episode, scene) maps to flat slot i; 0 elsewhere. If a
        named episode has a nonzero episode_alpha but no scene_alphas entry,
        its scenes are blended uniformly."""
        num_flat = len(self.system.episodes_metadata)
        flat_alphas = [0.0] * num_flat
        for ep_name, ep_alpha in episode_alphas.items():
            if ep_alpha == 0 or ep_name not in self.episodes:
                continue
            episode = self.episodes[ep_name]
            scene_dist = scene_alphas.get(ep_name) or {s: 1.0 / len(episode.scenes) for s in episode.scene_names}
            for scene_name, sc_alpha in scene_dist.items():
                if scene_name not in episode.scenes:
                    continue
                flat_idx = episode.scenes[scene_name].flat_idx
                flat_alphas[flat_idx] = ep_alpha * sc_alpha
        return flat_alphas

    def generate(self, prompt_ids: torch.Tensor, episode_alphas: Dict[str, float],
                 scene_alphas: Optional[Dict[str, Dict[str, float]]] = None,
                 max_new_tokens: int = 40, temperature: float = 1.0) -> torch.Tensor:
        """Blends across hierarchical episodes/scenes in a single generation call."""
        flat_alphas = self._composed_alphas(episode_alphas, scene_alphas or {})
        return self.system.generate(prompt_ids, max_new_tokens=max_new_tokens,
                                     temperature=temperature, alphas=flat_alphas)

    def generate_drift(self, prompt_ids: torch.Tensor,
                        steps: List[Tuple[str, str, int]], temperature: float = 0.9) -> torch.Tensor:
        """Drifts across a sequence of (episode_name, scene_name, num_tokens)
        steps within one continuous generation -- e.g.
            [("trial", "opening_statement", 15),
             ("trial", "cross_examination", 15),
             ("trial", "verdict", 15)]
        generates a narrative that moves scene-to-scene within one
        hierarchical episode (or across different hierarchical episodes
        entirely, if the step names differ)."""
        device = next(self.system.parameters()).device
        generated = prompt_ids.to(device)
        for episode_name, scene_name, num_tokens in steps:
            alphas = self._composed_alphas({episode_name: 1.0}, {episode_name: {scene_name: 1.0}})
            generated = self.system.generate(generated, max_new_tokens=num_tokens,
                                              temperature=temperature, alphas=alphas)
        return generated

    def resonance_summary(self, generated: torch.Tensor) -> Dict[str, Dict[str, float]]:
        """Per-(episode, scene) mean resonance at the current position, for
        inspection or as input features to a HierarchicalController."""
        flat_resonance = self.system._resonance_features(generated)
        num_modes = self.system.num_modes
        per_flat = flat_resonance.view(len(self.system.episodes_metadata), num_modes).mean(dim=-1)
        summary = {}
        for ep_name, episode in self.episodes.items():
            summary[ep_name] = {scene.name: float(per_flat[scene.flat_idx]) for scene in episode.scenes.values()}
        return summary


class HierarchicalController(nn.Module):
    """Two-level meta-controller: an episode-level head picks which
    hierarchical episode ('trial') is active, and a scene-level head --
    conditioned on the chosen episode-level distribution -- picks which
    scene within each episode is active. Mirrors SaddleController's
    resonance-driven design but at (episode, scene) granularity instead of
    per-flat-episode; a forward-only policy (not yet REINFORCE-trained like
    SaddleController -- meant for direct use or as a starting point for the
    same training loop, since the scoring/reward machinery already exists).

    Input is a fixed-size grid of per-scene resonance, padded to
    max_scenes_per_episode per episode so the input size doesn't depend on
    how many scenes any particular episode actually has.
    """
    def __init__(self, episode_names: List[str], max_scenes_per_episode: int, hidden_dim: int = 64):
        super().__init__()
        self.episode_names = episode_names
        self.num_episodes = len(episode_names)
        self.max_scenes = max_scenes_per_episode
        in_dim = self.num_episodes * self.max_scenes
        self.episode_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, self.num_episodes),
        )
        self.scene_net = nn.Sequential(
            nn.Linear(in_dim + self.num_episodes, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, self.num_episodes * self.max_scenes),
        )

    def forward(self, flat_resonance: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """flat_resonance: (num_episodes * max_scenes,) padded per-scene
        resonance. Returns (episode_alphas: (num_episodes,),
        scene_alphas: (num_episodes, max_scenes), each row summing to 1)."""
        episode_logits = self.episode_net(flat_resonance)
        episode_alphas = F.softmax(episode_logits, dim=-1)
        scene_input = torch.cat([flat_resonance, episode_alphas], dim=-1)
        scene_logits = self.scene_net(scene_input).view(self.num_episodes, self.max_scenes)
        scene_alphas = F.softmax(scene_logits, dim=-1)
        return episode_alphas, scene_alphas

    def act(self, hsystem: HierarchicalEpisodicSystem, generated: torch.Tensor) -> Dict[str, Dict[str, float]]:
        """Convenience: reads live resonance from `hsystem` for the given
        generated sequence, runs forward(), and returns the ALREADY-COMPOSED
        {episode_name: {scene_name: episode_alpha * scene_alpha}} dict (the
        product, not the two levels separately). Use it as the `scene_alphas`
        argument to hsystem.generate(), with `episode_alphas` set to 1.0 for
        every episode present in the result -- since the composition has
        already been done here, episode_alphas should not multiply in again:

            composed = controller.act(hsystem, generated)
            out = hsystem.generate(generated,
                                    episode_alphas={name: 1.0 for name in composed},
                                    scene_alphas=composed)
        """
        summary = hsystem.resonance_summary(generated)
        device = next(hsystem.system.parameters()).device
        flat = torch.zeros(self.num_episodes * self.max_scenes, device=device)
        for i, ep_name in enumerate(self.episode_names):
            scenes = list(hsystem.episodes[ep_name].scene_names)
            for j, scene_name in enumerate(scenes[:self.max_scenes]):
                flat[i * self.max_scenes + j] = summary[ep_name][scene_name]

        episode_alphas, scene_alphas = self.forward(flat)
        result = {}
        for i, ep_name in enumerate(self.episode_names):
            scenes = list(hsystem.episodes[ep_name].scene_names)
            result[ep_name] = {
                scene_name: float(episode_alphas[i]) * float(scene_alphas[i, j])
                for j, scene_name in enumerate(scenes[:self.max_scenes])
            }
        return result

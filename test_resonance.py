"""Resonance gating must discriminate between episodes.

Synthetic stand-in for real transformer hidden states: a large shared
component (what GPT-2's hidden states actually look like -- every token
sits near a common direction) plus a small per-episode direction. Without
centering, the shared component dominates the cosine and every mode scores
the same; the gate goes flat and blending/flip/controller all collapse.
"""
import torch
from episodic_memory import EpisodicLayer


def _layer_with_episodes(hidden_dim=64, num_episodes=4, shared=10.0, specific=1.0):
    torch.manual_seed(0)
    layer = EpisodicLayer(torch.nn.Linear(hidden_dim, hidden_dim), hidden_dim, num_modes=1)
    common = torch.randn(hidden_dim) * shared
    traces = []
    for e in range(num_episodes):
        direction = torch.zeros(hidden_dim)
        direction[e * 8:(e + 1) * 8] = specific
        h = common + direction + torch.randn(32, hidden_dim) * 0.05
        idx = layer.add_episode()
        layer.update_center(h)
        layer.episodes[idx][0][0].set_resonance_key(h)
        traces.append(h)
    return layer, traces


def _spread(layer, traces, center):
    """Max-minus-min resonance across episodes, for each episode's own text.
    A working gate scores an episode's own key well above the others."""
    out = []
    for own, h in enumerate(traces):
        scores = torch.stack([
            modes[0].compute_resonance(h.unsqueeze(0), center).mean()
            for modes, _ in layer.episodes
        ])
        out.append((own, scores))
    return out


def test_centering_discriminates():
    layer, traces = _layer_with_episodes()

    for own, scores in _spread(layer, traces, None):
        assert scores.max() - scores.min() < 0.05, (
            f"uncentered keys unexpectedly discriminating: {scores.tolist()}")

    for own, scores in _spread(layer, traces, layer.key_center):
        assert scores.argmax().item() == own, (
            f"episode {own} did not score its own key highest: {scores.tolist()}")
        assert scores.max() - scores.min() > 0.5, (
            f"centered spread too small to gate on: {scores.tolist()}")


def test_center_is_running_mean():
    layer, traces = _layer_with_episodes()
    expected = torch.cat(traces).mean(dim=0)
    assert torch.allclose(layer.key_center, expected, atol=1e-4), \
        "key_center drifted from the true mean over all encoded tokens"
    assert layer.center_count.item() == sum(t.shape[0] for t in traces)


def test_no_center_matches_old_behaviour():
    """center=None must leave scores exactly as they were before this change."""
    layer, traces = _layer_with_episodes()
    mode = layer.episodes[0][0][0]
    h = traces[0].unsqueeze(0)
    key_normed = mode.resonance_key / mode.key_norm
    expected = (h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)) @ key_normed
    assert torch.allclose(mode.compute_resonance(h), expected, atol=1e-6)


if __name__ == "__main__":
    test_centering_discriminates()
    test_center_is_running_mean()
    test_no_center_matches_old_behaviour()
    print("resonance centering: all checks passed")

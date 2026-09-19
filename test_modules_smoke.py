"""Smoke checks for the three modules the demo exercises but nothing asserted on:
hierarchical.py, auto_inject.py and meta.py.

These are not behaviour tests -- they pin down the contracts that silently break
when episodic_memory.py changes underneath them: shapes, key sets, and the
routing decisions (create a new voice vs. refine an existing one) that the demo
prints but never checks. Runs on CPU with gpt2 in ~3 minutes.
"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from auto_inject import AutoEpisodeInjector
from episodic_memory import EpisodicMemorySystem
from hierarchical import HierarchicalEpisodicSystem
from meta import MetaCognitionLayer, live_feature_step

LEGAL = ("The defendant hereby moves this Court for an order dismissing the complaint "
         "for failure to state a claim upon which relief can be granted.")
MYTH = ("And lo, the jackal-headed god did stand before the scales of eternal judgment, "
        "and the heart was weighed against the feather of Ma'at.")
RECIPE = ("Whisk three eggs with a pinch of salt, then fold in the flour a spoonful "
          "at a time until the batter runs smooth off the back of a spoon.")


def _system(num_modes=4, rank=8):
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    base = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    mid = base.config.n_layer // 2
    system = EpisodicMemorySystem(base_model=base, layer_indices=[mid, mid + 1],
                                  hidden_dim=base.config.n_embd, num_modes=num_modes, rank=rank)
    return system, tokenizer


def test_hierarchical_composes_scene_alphas():
    """Episode-level weights must distribute over their scenes and land in the
    flat alpha vector the engine actually consumes -- this is the only place
    the two-level naming is reconciled with the engine's flat episode list."""
    system, tokenizer = _system()
    h = HierarchicalEpisodicSystem(system)
    h.add_hierarchical_episode("trial", {"opening": LEGAL, "verdict": MYTH}, tokenizer,
                               num_epochs=6, device="cpu")

    flat = h._composed_alphas({"trial": 1.0}, {"trial": {"opening": 1.0, "verdict": 0.0}})
    assert len(flat) == len(system.episodes_metadata), (len(flat), system.episodes_metadata)
    assert abs(sum(flat) - 1.0) < 1e-5, f"composed alphas must stay a distribution: {flat}"
    assert flat[0] > flat[1], f"'opening' was weighted 1.0 but did not dominate: {flat}"

    prompt = torch.tensor(tokenizer.encode("The verdict of the river trial"), dtype=torch.long)
    out = h.generate(prompt, {"trial": 1.0}, {"trial": {"opening": 0.5, "verdict": 0.5}},
                     max_new_tokens=8)
    assert out.shape[0] > prompt.shape[0], "hierarchical generate produced no new tokens"

    summary = h.resonance_summary(out)
    assert set(summary) == {"trial"} and set(summary["trial"]) == {"opening", "verdict"}, summary


def test_auto_inject_refuses_to_route_on_a_dead_signal():
    """On gpt2 (124M) an episode's own training text resonates with its own key
    no more strongly than neutral prose does -- measured self-resonance -0.0007,
    with a near-duplicate, an unrelated myth and a recipe all within 0.002 of
    each other and the sign flipping between runs. Routing on that is routing on
    noise, so observe() must skip rather than create or refine. End-to-end
    routing on a signal that IS informative is exercised by demo.py on
    gpt2-large (near-duplicate 0.17 vs. novel 0.014)."""
    system, tokenizer = _system()
    legal_ids = torch.tensor(tokenizer.encode(LEGAL), dtype=torch.long)
    system.train_episode(legal_ids, system.encode_episode(legal_ids, name="legal"),
                         num_epochs=20, lr=1e-3, device="cpu")
    injector = AutoEpisodeInjector(system, tokenizer, device="cpu",
                                   encode_num_epochs=5, refine_num_epochs=5)
    injector.seed("legal", LEGAL)

    before = len(system.episodes_metadata)
    entry = injector.observe(RECIPE)
    assert entry["action"] == "skipped", entry
    assert "too weak" in entry["reason"], entry
    assert len(system.episodes_metadata) == before, "skipped observation still mutated the voice set"
    assert isinstance(injector.summary(), str)


def test_auto_inject_thresholds_are_fractions_of_self_resonance():
    """The routing decision itself, on a signal stubbed to be informative.
    Thresholds are fractions of an episode's own self-resonance, so the same
    values hold whatever the base model's resonance magnitudes happen to be --
    the absolute thresholds these replaced sent every observation down the
    'create' branch on any model smaller than the one they were tuned on."""
    system, tokenizer = _system()
    legal_ids = torch.tensor(tokenizer.encode(LEGAL), dtype=torch.long)
    system.train_episode(legal_ids, system.encode_episode(legal_ids, name="legal"),
                         num_epochs=6, lr=1e-3, device="cpu")
    injector = AutoEpisodeInjector(system, tokenizer, device="cpu",
                                   encode_num_epochs=5, refine_num_epochs=5)
    injector.seed("legal", LEGAL)
    injector._ensure_baseline()

    # Freeze the signal so only the decision logic is under test. Re-stubbed on
    # every call because a 'created' verdict grows the episode set and a
    # 'refined' one invalidates the cached scores.
    injector._ensure_baseline = lambda: None
    injector._ensure_self_scores = lambda: None

    def route(fraction, scale):
        """An episode whose self-resonance is `scale`, matched by text that
        scores `fraction` of it."""
        n = len(injector.episode_names)
        injector._baseline = torch.zeros(n)
        injector._self_scores = torch.full((n,), scale)
        injector._resonance_against_all = lambda ids, f=fraction, sc=scale, k=n: torch.full((k,), f * sc)
        return injector.observe(RECIPE)["action"]

    for scale in (0.2, 0.002):  # gpt2-large-ish and gpt2-ish magnitudes
        assert route(0.9, scale) == "refined", scale
        assert route(0.1, scale) == "created", scale
        assert route(0.35, scale) == "skipped", scale  # between the thresholds


def test_meta_cognition_heads_and_live_features():
    """MetaCognitionLayer must emit all four heads, and live_feature_step must
    produce exactly the feature width it was trained on -- a mismatch here is a
    silent wrong-shape commentary rather than an exception."""
    system, tokenizer = _system()
    for name, text in (("legal", LEGAL), ("myth", MYTH)):
        tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        system.train_episode(tokens, system.encode_episode(tokens, name=name),
                             num_epochs=4, lr=1e-3, device="cpu")

    meta = MetaCognitionLayer(num_episodes=2, seq_len=4)
    meta.train_on_synthetic(num_episodes_check=2, num_samples=200, num_epochs=2,
                            device="cpu", seed=0)

    generated = torch.tensor(tokenizer.encode("The judgment of the heart"), dtype=torch.long)
    step = live_feature_step(system, generated, alphas=[0.5, 0.5], temperature=1.1)
    history = torch.stack([step] * 4)
    assert history.shape[0] == 4, history.shape

    out = meta(history.unsqueeze(0))
    assert set(out) >= {"dominant", "saddle", "exploring", "triggered"}, sorted(out)

    text = meta.comment(history, ["legal", "myth"], temperature_now=1.1)
    assert isinstance(text, str) and text.strip(), "meta commentary came back empty"


if __name__ == "__main__":
    test_hierarchical_composes_scene_alphas()
    print("hierarchical: passed")
    test_auto_inject_refuses_to_route_on_a_dead_signal()
    test_auto_inject_thresholds_are_fractions_of_self_resonance()
    print("auto_inject: passed")
    test_meta_cognition_heads_and_live_features()
    print("meta: passed")

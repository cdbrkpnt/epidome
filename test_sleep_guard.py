"""The sleep phase must never ship a worse base model.

Crystallization quality depends on which proto-sequences the explore phase
happens to find, so on a real run it sometimes helps and sometimes hurts --
observed on gpt2-large as held-out perplexity 8.303 -> 8.298 on one run and
8.303 -> 8.312 on the next, with identical code. sleep(validation_ids=...)
scores every scale and keeps the best, including reverting entirely.

Runs on CPU with gpt2 in ~2 minutes. Also covers the two bugs that came with
it: base_perplexity leaving every episodic layer gated off (it left the whole
Gradio app generating plain GPT-2 after one Sleep click), and the Voice Fusion
Studio sleep button not validating at all.
"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from episodic_memory import EpisodicMemorySystem

HELD_OUT = ("The court finds that the defendant's motion for summary judgment is denied. "
            "The evidence fails to establish the absence of a genuine issue of material fact.")
EPISODES = {
    "legal": ("The defendant hereby moves this Court for an order dismissing the complaint "
              "for failure to state a claim upon which relief can be granted."),
    "myth": ("And lo, the jackal-headed god did stand before the scales of eternal judgment, "
             "and the heart was weighed against the feather of Ma'at."),
}


def _build():
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    base = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    mid = base.config.n_layer // 2
    system = EpisodicMemorySystem(base_model=base, layer_indices=[mid, mid + 1],
                                  hidden_dim=base.config.n_embd, num_modes=4, rank=8)
    for name, text in EPISODES.items():
        tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        idx = system.encode_episode(tokens, name=name)
        system.train_episode(tokens, idx, num_epochs=10, lr=1e-3, device="cpu")
    return system, tokenizer


def test_sleep_never_regresses_the_base():
    system, tokenizer = _build()
    held_out = torch.tensor(tokenizer.encode(HELD_OUT), dtype=torch.long)
    prompts = ["The judgment of the heart", "In the court of eternal night"]

    pre = system.base_perplexity(held_out)
    summary = system.sleep(prompts, tokenizer, num_samples=24, max_tokens=20,
                           ppl_threshold=1e9, rank=4, crystallize_lr=1.0,
                           validation_ids=held_out)
    post = system.base_perplexity(held_out)

    # Without this the test passes vacuously: too few proto-sequences makes
    # sleep() bail before it ever reaches the validation it is meant to check.
    assert summary["proto_sequences"] >= 3, summary
    assert summary["kept_scale"] is not None, "validation path never ran"

    # The whole point of the guard: whatever the explore phase found, the base
    # is never left worse than it started. Scale 0.0 (full revert) is always in
    # the grid, so this holds even when crystallization is useless.
    assert post <= pre + 1e-6, f"sleep regressed the base: {pre:.4f} -> {post:.4f}"

    # base_perplexity must restore gating -- the local copies it replaced left
    # use_episodes False forever, silently disabling every trained voice.
    assert all(system.episodic_layers[str(i)].use_episodes for i in system.layer_indices), \
        "base_perplexity left episodic layers gated off"
    return pre, post, summary


def test_blend_bonus_peaks_on_a_two_way_split():
    """The controller's shaping term: 2 * (second-largest alpha). It must
    prefer a 50/50 saddle over both a pure episode and a uniform tie -- the
    entropy bonus it replaced ranked uniform highest, which is why the policy
    froze at [0.25, 0.25, 0.25, 0.25]."""
    def bonus(alphas):
        a = torch.tensor(alphas)
        return float(2.0 * torch.topk(a, 2).values[-1])

    pure = bonus([1.0, 0.0, 0.0, 0.0])
    uniform = bonus([0.25, 0.25, 0.25, 0.25])
    saddle = bonus([0.5, 0.5, 0.0, 0.0])
    assert saddle > uniform > pure, f"{saddle=} {uniform=} {pure=}"
    assert abs(saddle - 1.0) < 1e-6 and abs(pure) < 1e-6


def test_is_saddle_is_scale_free():
    """journal.is_saddle compares the runner-up to the winner rather than to
    an absolute number, so it gives the same verdict whatever the resonance
    magnitudes happen to be on a given base model."""
    from journal import is_saddle_from_resonance

    def is_saddle(calibrated):
        return is_saddle_from_resonance(torch.tensor(calibrated))

    assert is_saddle([0.06, 0.05, -0.01, -0.02])          # two episodes competing
    assert is_saddle([0.006, 0.005, -0.001, -0.002])      # same shape, 10x smaller
    assert not is_saddle([0.06, 0.01, -0.01, -0.02])      # one clear winner
    assert not is_saddle([0.006, 0.001, -0.001, -0.002])  # same shape, 10x smaller


if __name__ == "__main__":
    test_blend_bonus_peaks_on_a_two_way_split()
    test_is_saddle_is_scale_free()
    print("blend bonus + saddle rule: passed")
    pre, post, summary = test_sleep_never_regresses_the_base()
    print(f"sleep guard: {summary['proto_sequences']} proto-sequences, "
          f"kept scale={summary['kept_scale']}, "
          f"held-out ppl {pre:.4f} -> {post:.4f} (never worse): passed")

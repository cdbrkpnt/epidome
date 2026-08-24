"""
Evaluation harness for the Episodic Memory Hallucinator.

Provides quantitative evidence for whether weight-space episodic blending is
doing something qualitatively different from naive text interpolation /
retrieval:

- Mode Purity: does a "pure" episode blend actually reuse that episode's own
  distinctive vocabulary (content-word overlap, stopwords excluded)?
- Saddle Novelty: does a 50/50 blend produce more novel bigrams than either
  pure episode does on its own, i.e. genuine synthesis rather than an
  artifact of comparing against a short source text?
- Resonance Flip: after switching alphas mid-generation, how quickly does
  the model's own resonance signal (not just the alpha gate) track the
  switch?

All tests operate on the *newly generated* tokens only (the prompt itself is
excluded, since it isn't evidence of episodic style).
"""
import re
import torch
from typing import Dict, List

# A short, standard English stopword list. Purity is measured on content
# words only -- otherwise near-universal function words ("the", "of", "is")
# would dominate the overlap score regardless of episode-specific style,
# making legal and myth generations look equally "pure" against either
# episode's vocabulary.
STOPWORDS = {
    "a", "an", "the", "of", "to", "and", "in", "is", "was", "were", "are",
    "be", "been", "being", "for", "on", "with", "as", "by", "at", "from",
    "that", "this", "these", "those", "it", "its", "but", "or", "not",
    "no", "if", "then", "than", "so", "such", "into", "upon", "which",
    "who", "whom", "his", "her", "their", "he", "she", "they", "them",
    "i", "you", "we", "do", "does", "did", "has", "have", "had", "will",
    "would", "shall", "should", "can", "could", "may", "might", "must",
    "there", "here", "when", "where", "how", "what", "all", "any", "each",
    "other", "some", "one", "two", "s", "t", "d", "ll", "m", "re", "ve",
}

_WORD_RE = re.compile(r"[a-z']+")


def _content_words(text: str) -> List[str]:
    words = _WORD_RE.findall(text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def _ngrams(token_ids: List[int], n: int):
    return set(tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1))


def _ids(tokens) -> List[int]:
    return tokens.cpu().tolist() if torch.is_tensor(tokens) else list(tokens)


def mode_purity_test(system, tokenizer, episode_tokens, alphas: List[float], prompt_ids,
                      max_new_tokens: int = 100, temperature: float = 0.8) -> Dict:
    """Generates under a (near-)pure episode blend and measures what fraction
    of the newly generated CONTENT words (stopwords excluded) also appear in
    that episode's own training vocabulary -- i.e. did the model actually
    reuse this episode's distinctive terms, versus just producing generic,
    grammatically-fluent English. Word-level rather than exact n-gram
    matching, since with a training episode of only ~50-70 tokens, requiring
    exact multi-token *sequence* matches is closer to testing memorization
    than testing style."""
    prompt_len = len(_ids(prompt_ids))
    gen = system.generate(prompt_ids, max_new_tokens=max_new_tokens,
                           temperature=temperature, alphas=alphas)
    gen_text = tokenizer.decode(_ids(gen)[prompt_len:], skip_special_tokens=True)
    episode_text = tokenizer.decode(_ids(episode_tokens), skip_special_tokens=True)

    gen_words = set(_content_words(gen_text))
    episode_words = set(_content_words(episode_text))
    matched = sum(1 for w in gen_words if w in episode_words)
    overlap = matched / len(gen_words) if gen_words else 0.0

    return {
        "overlap": overlap,
        "gen_words": len(gen_words),
        "matched": matched,
        "text": tokenizer.decode(_ids(gen), skip_special_tokens=True),
    }


def _snippet(text: str, width: int = 180) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width] + "..."


def _novelty(gen_ids: List[int], source_ngrams: set, n: int, text: str = "") -> Dict:
    gen_ngrams = _ngrams(gen_ids, n)
    novel = sum(1 for g in gen_ngrams if g not in source_ngrams)
    novelty = novel / len(gen_ngrams) if gen_ngrams else 0.0
    return {"novelty": novelty, "gen_ngrams": len(gen_ngrams), "novel": novel, "text": text}


def saddle_novelty_test(system, tokenizer, episode_a_tokens, episode_b_tokens,
                         alphas_a: List[float], alphas_b: List[float], alphas_blend: List[float],
                         prompt_ids, n: int = 2, max_new_tokens: int = 100,
                         temperature_blend: float = 1.1, temperature_pure: float = 0.8) -> Dict:
    """Generates from a blended saddle state and measures what fraction of
    the newly generated n-grams (bigrams by default) appear in NEITHER
    source episode -- but compares this against the same novelty measure for
    PURE-episode generations. With a short source text, almost any
    generation scores some novelty trivially; the meaningful evidence of
    genuine synthesis is the blend scoring *more* novel than either pure
    mode does on its own, not novelty in absolute terms."""
    prompt_len = len(_ids(prompt_ids))
    source_ngrams = _ngrams(_ids(episode_a_tokens), n) | _ngrams(_ids(episode_b_tokens), n)

    gen_blend = system.generate(prompt_ids, max_new_tokens=max_new_tokens,
                                 temperature=temperature_blend, alphas=alphas_blend)
    gen_a = system.generate(prompt_ids, max_new_tokens=max_new_tokens,
                             temperature=temperature_pure, alphas=alphas_a)
    gen_b = system.generate(prompt_ids, max_new_tokens=max_new_tokens,
                             temperature=temperature_pure, alphas=alphas_b)

    blend_text = tokenizer.decode(_ids(gen_blend), skip_special_tokens=True)
    a_text = tokenizer.decode(_ids(gen_a), skip_special_tokens=True)
    b_text = tokenizer.decode(_ids(gen_b), skip_special_tokens=True)

    blend = _novelty(_ids(gen_blend)[prompt_len:], source_ngrams, n, text=blend_text)
    pure_a = _novelty(_ids(gen_a)[prompt_len:], source_ngrams, n, text=a_text)
    pure_b = _novelty(_ids(gen_b)[prompt_len:], source_ngrams, n, text=b_text)
    baseline = (pure_a["novelty"] + pure_b["novelty"]) / 2

    return {
        "blend": blend,
        "pure_a": pure_a,
        "pure_b": pure_b,
        "baseline_novelty": baseline,
        "excess_novelty": blend["novelty"] - baseline,
        "text": tokenizer.decode(_ids(gen_blend), skip_special_tokens=True),
    }


@torch.no_grad()
def resonance_flip_test(system, tokenizer, prompt_ids, from_episode: int, to_episode: int,
                         switch_after_tokens: int = 15, max_new_tokens: int = 20,
                         temperature: float = 0.9) -> Dict:
    """Generates under alphas favoring `from_episode`, switches to
    `to_episode` mid-generation (mirroring the manual-drift demo), and
    measures how many tokens after the switch it takes for the model's own
    resonance signal (mean resonance per episode, from
    EpisodicMemorySystem._resonance_features) to actually flip toward the
    new episode -- as opposed to just following the alpha gate. A fast flip
    indicates resonance is tracking real content shifts in the hidden
    states, not passively mirroring whatever alpha was set."""
    device = next(system.parameters()).device
    num_episodes = len(system.episodes_metadata)
    num_modes = system.num_modes

    alphas_from = [0.0] * num_episodes
    alphas_from[from_episode] = 1.0
    alphas_to = [0.0] * num_episodes
    alphas_to[to_episode] = 1.0

    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].use_episodes = True

    generated = system.generate(prompt_ids, max_new_tokens=switch_after_tokens,
                                 temperature=temperature, alphas=alphas_from)

    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].set_alphas(alphas_to)

    flip_token = None
    per_step_resonance = []
    for step in range(max_new_tokens):
        resonance = system._resonance_features(generated)
        per_episode_mean = resonance.view(num_episodes, num_modes).mean(dim=-1)
        dominant = int(torch.argmax(per_episode_mean).item())
        per_step_resonance.append([round(v, 4) for v in per_episode_mean.tolist()])
        if flip_token is None and dominant == to_episode:
            flip_token = step

        outputs = system.base_model(generated.unsqueeze(0).to(device))
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
        probs = torch.softmax(logits[0, -1, :] / temperature, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated = torch.cat([generated, next_token], dim=0)

    return {
        "flip_token": flip_token,  # None if it never flipped within max_new_tokens
        "per_step_resonance": per_step_resonance,
        "text": tokenizer.decode(_ids(generated), skip_special_tokens=True),
    }


def run_eval_suite(system, tokenizer, episode_texts: Dict[str, str],
                    episode_ids_by_name: Dict[str, int], prompt_ids,
                    n_novelty: int = 2, max_new_tokens: int = 100) -> Dict:
    """Runs all three tests between the first two named episodes and prints
    a pass/fail summary against the targets: purity > 60%, blend novelty
    exceeds the pure-mode baseline by >20 points, flip < 3 tokens. Returns
    the raw results for further inspection."""
    names = list(episode_ids_by_name.keys())
    assert len(names) >= 2, "Need at least 2 episodes for the eval suite."
    name_a, name_b = names[0], names[1]
    idx_a, idx_b = episode_ids_by_name[name_a], episode_ids_by_name[name_b]
    tok_a = torch.tensor(tokenizer.encode(episode_texts[name_a]), dtype=torch.long)
    tok_b = torch.tensor(tokenizer.encode(episode_texts[name_b]), dtype=torch.long)

    num_episodes = len(system.episodes_metadata)
    alphas_a = [0.0] * num_episodes
    alphas_a[idx_a] = 1.0
    alphas_b = [0.0] * num_episodes
    alphas_b[idx_b] = 1.0
    alphas_blend = [0.0] * num_episodes
    alphas_blend[idx_a] = 0.5
    alphas_blend[idx_b] = 0.5

    print("\n" + "=" * 60)
    print("MODE PURITY TEST (content-word overlap, target >60%)")
    print("=" * 60)
    purity_a = mode_purity_test(system, tokenizer, tok_a, alphas_a, prompt_ids, max_new_tokens=max_new_tokens)
    print(f"  {name_a}: overlap = {purity_a['overlap']*100:.1f}% "
          f"({purity_a['matched']}/{purity_a['gen_words']} content words) "
          f"-> {'PASS' if purity_a['overlap'] > 0.6 else 'FAIL'}")
    print(f"    text: {_snippet(purity_a['text'])}")
    purity_b = mode_purity_test(system, tokenizer, tok_b, alphas_b, prompt_ids, max_new_tokens=max_new_tokens)
    print(f"  {name_b}: overlap = {purity_b['overlap']*100:.1f}% "
          f"({purity_b['matched']}/{purity_b['gen_words']} content words) "
          f"-> {'PASS' if purity_b['overlap'] > 0.6 else 'FAIL'}")
    print(f"    text: {_snippet(purity_b['text'])}")

    print("\n" + "=" * 60)
    print(f"SADDLE NOVELTY TEST ({n_novelty}-grams, target: blend exceeds pure-mode baseline by >20pts)")
    print("=" * 60)
    novelty = saddle_novelty_test(system, tokenizer, tok_a, tok_b, alphas_a, alphas_b, alphas_blend,
                                   prompt_ids, n=n_novelty, max_new_tokens=max_new_tokens)
    print(f"  pure {name_a} novelty:   {novelty['pure_a']['novelty']*100:.1f}%")
    print(f"    text: {_snippet(novelty['pure_a']['text'])}")
    print(f"  pure {name_b} novelty:   {novelty['pure_b']['novelty']*100:.1f}%")
    print(f"    text: {_snippet(novelty['pure_b']['text'])}")
    print(f"  baseline (avg pure):     {novelty['baseline_novelty']*100:.1f}%")
    print(f"  {name_a}+{name_b} blend novelty: {novelty['blend']['novelty']*100:.1f}% "
          f"(excess over baseline: {novelty['excess_novelty']*100:+.1f}pts) "
          f"-> {'PASS' if novelty['excess_novelty'] > 0.2 else 'FAIL'}")
    print(f"    text: {_snippet(novelty['blend']['text'])}")

    print("\n" + "=" * 60)
    print("RESONANCE FLIP TEST (target <3 tokens to flip)")
    print("=" * 60)
    flip_ab = resonance_flip_test(system, tokenizer, prompt_ids, from_episode=idx_a, to_episode=idx_b)
    flip_str = f"{flip_ab['flip_token']} tokens" if flip_ab['flip_token'] is not None else "never flipped"
    passed = flip_ab['flip_token'] is not None and flip_ab['flip_token'] < 3
    print(f"  {name_a} -> {name_b}: flipped after {flip_str} -> {'PASS' if passed else 'FAIL'}")
    print(f"    resonance trail (per episode, per step): {flip_ab['per_step_resonance'][:8]}")
    print(f"    text: {_snippet(flip_ab['text'])}")
    flip_ba = resonance_flip_test(system, tokenizer, prompt_ids, from_episode=idx_b, to_episode=idx_a)
    flip_str = f"{flip_ba['flip_token']} tokens" if flip_ba['flip_token'] is not None else "never flipped"
    passed = flip_ba['flip_token'] is not None and flip_ba['flip_token'] < 3
    print(f"  {name_b} -> {name_a}: flipped after {flip_str} -> {'PASS' if passed else 'FAIL'}")
    print(f"    resonance trail (per episode, per step): {flip_ba['per_step_resonance'][:8]}")
    print(f"    text: {_snippet(flip_ba['text'])}")

    return {
        "purity": {name_a: purity_a, name_b: purity_b},
        "novelty": novelty,
        "flip": {f"{name_a}->{name_b}": flip_ab, f"{name_b}->{name_a}": flip_ba},
    }

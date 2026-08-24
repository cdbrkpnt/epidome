"""
Phase 7 -- The Phenomenological Question: is weight-space episodic memory
(System A, this repo's architecture) functionally different from vector
retrieval / RAG (System B, a naive baseline built from the same two episode
texts)?

Honest scope note: this module builds the full generation + automated-metric
+ statistical-comparison pipeline, and exports a CSV for human ratings. It
CANNOT fabricate real human judgment -- "voice consistency" in particular is
inherently subjective and the spec's own target (paired human ratings on
10-1000 samples) requires an actual person to fill in the exported CSV. What
runs automatically here are three *proxy* metrics (documented as such, not a
substitute for human ratings):

    - coherence_proxy: -perplexity of the generated continuation under the
      frozen base model (unmodified by either system), so both systems are
      scored on a common, unbiased yardstick rather than System A being
      graded by its own boosted self-assessment.
    - novelty_proxy: fraction of generated bigrams that appear in neither
      source episode's text (same measure as eval.py's saddle_novelty_test).
    - voice_consistency_proxy: Jaccard similarity between the bigram sets of
      the generation's first and second half. Two genuinely distinct
      "stitched together" halves would diverge in local n-gram statistics
      more than a single consistent voice would; this is a coarse automated
      stand-in for "does this feel like one mind or two", not a replacement
      for it.

The spec's target sample size is 1000 per system; that's impractical to
actually run and review here, so num_samples defaults to a small,
Colab-feasible value and is a plain parameter to scale up.
"""
import csv
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from eval import _ngrams, _ids


@torch.no_grad()
def _perplexity_under_base(system, generated_ids: List[int], prompt_len: int) -> float:
    """Perplexity of generated_ids[prompt_len:] under the frozen base model
    only (use_episodes=False on all episodic layers), used as a common,
    system-agnostic coherence yardstick."""
    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].use_episodes = False
    device = next(system.parameters()).device
    gen = torch.tensor(generated_ids, dtype=torch.long, device=device)
    outputs = system.base_model(gen.unsqueeze(0))
    logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
    log_probs = F.log_softmax(logits[0, :-1], dim=-1)
    targets = gen[1:]
    nll = -log_probs.gather(1, targets.unsqueeze(1)).mean()
    return float(torch.exp(nll))


def _novelty_proxy(generated_ids: List[int], prompt_len: int, source_ngrams: set, n: int = 2) -> float:
    gen_ngrams = _ngrams(generated_ids[prompt_len:], n)
    if not gen_ngrams:
        return 0.0
    novel = sum(1 for g in gen_ngrams if g not in source_ngrams)
    return novel / len(gen_ngrams)


def _voice_consistency_proxy(generated_ids: List[int], prompt_len: int, n: int = 2) -> float:
    body = generated_ids[prompt_len:]
    if len(body) < 2 * n:
        return 1.0  # too short to split meaningfully; treat as trivially consistent
    mid = len(body) // 2
    first_ngrams = _ngrams(body[:mid], n)
    second_ngrams = _ngrams(body[mid:], n)
    if not first_ngrams and not second_ngrams:
        return 1.0
    union = first_ngrams | second_ngrams
    intersection = first_ngrams & second_ngrams
    return len(intersection) / len(union) if union else 1.0


def generate_system_a(system, tokenizer, prompt_ids: torch.Tensor, alphas: List[float],
                       max_new_tokens: int = 60, temperature: float = 1.1) -> List[int]:
    """System A (ours): weight-space episodic blend."""
    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].use_episodes = True
    out = system.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=temperature, alphas=alphas)
    return _ids(out)


def generate_system_b(system, tokenizer, prompt_ids: torch.Tensor, episode_texts: List[str],
                       max_new_tokens: int = 60, temperature: float = 1.1) -> List[int]:
    """System B (baseline RAG): concatenate the episode texts as retrieved
    context ahead of the prompt, then generate from the UNMODIFIED base
    model (use_episodes=False) -- the standard "prepend retrieved chunks"
    pattern this repo's README contrasts itself against."""
    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].use_episodes = False
    device = next(system.parameters()).device
    context = " ".join(episode_texts)
    prompt_text = tokenizer.decode(_ids(prompt_ids), skip_special_tokens=True)
    rag_prompt = torch.tensor(tokenizer.encode(context + " " + prompt_text), dtype=torch.long)
    out = system.generate(rag_prompt, max_new_tokens=max_new_tokens, temperature=temperature, alphas=None)
    # Return only the (rag_context_prompt_len : end) slice re-based so the
    # "prompt_len" used downstream still corresponds to the actual visible
    # prompt, not the injected RAG context.
    return _ids(out)[len(rag_prompt) - len(prompt_ids):]


def run_experiment(system, tokenizer, episode_texts: Dict[str, str], prompt_ids: torch.Tensor,
                    alphas_blend: List[float], num_samples: int = 20, max_new_tokens: int = 60,
                    temperature: float = 1.1, csv_path: str = "phenomenological_experiment.csv") -> Dict:
    """Generates num_samples from System A (blended saddle) and num_samples
    from System B (RAG baseline), scores both with the three automated
    proxies, writes a CSV with empty rating columns for human evaluation,
    and returns the raw per-sample data plus proxy summary stats.

    NOTE ON SAMPLE SIZE: the original spec's target is 1000 per system.
    num_samples defaults to 20 here since that's what's actually reviewable
    and runnable in a reasonable Colab session; raise it directly if you
    have the time/compute budget (each sample is one generation call).
    """
    names = list(episode_texts.keys())
    source_ngrams = _ngrams(_ids(torch.tensor(tokenizer.encode(episode_texts[names[0]]))), 2) | \
        _ngrams(_ids(torch.tensor(tokenizer.encode(episode_texts[names[1]]))), 2)
    prompt_len = len(_ids(prompt_ids))

    rows = []
    for sample_id in range(num_samples):
        a_ids = generate_system_a(system, tokenizer, prompt_ids, alphas_blend, max_new_tokens, temperature)
        b_ids = generate_system_b(system, tokenizer, prompt_ids, list(episode_texts.values()),
                                   max_new_tokens, temperature)

        a_coherence = -_perplexity_under_base(system, a_ids, prompt_len)
        b_coherence = -_perplexity_under_base(system, b_ids, prompt_len)
        a_novelty = _novelty_proxy(a_ids, prompt_len, source_ngrams)
        b_novelty = _novelty_proxy(b_ids, prompt_len, source_ngrams)
        a_voice = _voice_consistency_proxy(a_ids, prompt_len)
        b_voice = _voice_consistency_proxy(b_ids, prompt_len)

        rows.append({
            "sample_id": sample_id, "system": "A", "text": tokenizer.decode(a_ids, skip_special_tokens=True),
            "coherence_proxy": a_coherence, "novelty_proxy": a_novelty, "voice_consistency_proxy": a_voice,
            "coherence_rating": "", "novelty_rating": "", "voice_consistency_rating": "",
        })
        rows.append({
            "sample_id": sample_id, "system": "B", "text": tokenizer.decode(b_ids, skip_special_tokens=True),
            "coherence_proxy": b_coherence, "novelty_proxy": b_novelty, "voice_consistency_proxy": b_voice,
            "coherence_rating": "", "novelty_rating": "", "voice_consistency_rating": "",
        })

    fieldnames = ["sample_id", "system", "text", "coherence_proxy", "novelty_proxy",
                  "voice_consistency_proxy", "coherence_rating", "novelty_rating", "voice_consistency_rating"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {"rows": rows, "csv_path": csv_path}


def summarize_and_test(rows: List[Dict], metric: str = "proxy") -> Dict:
    """Paired comparison of System A vs. System B across the three
    automated proxy metrics (metric='proxy') or, once a human has filled in
    the exported CSV's rating columns, the human ratings themselves
    (metric='rating'). Uses a paired Wilcoxon signed-rank test (scipy) --
    non-parametric, appropriate for small N and doesn't assume normally
    distributed differences. Falls back to reporting only the mean
    difference if scipy isn't available.
    """
    a_by_id = {r["sample_id"]: r for r in rows if r["system"] == "A"}
    b_by_id = {r["sample_id"]: r for r in rows if r["system"] == "B"}
    suffix = "_proxy" if metric == "proxy" else "_rating"

    results = {}
    for base_metric in ["coherence", "novelty", "voice_consistency"]:
        key = base_metric + suffix
        pairs = []
        for sid in a_by_id:
            if sid not in b_by_id:
                continue
            a_val, b_val = a_by_id[sid][key], b_by_id[sid][key]
            if a_val in (None, "") or b_val in (None, ""):
                continue  # unrated (human ratings may be partially filled)
            pairs.append((float(a_val), float(b_val)))

        if not pairs:
            results[base_metric] = {"n": 0, "note": "no paired data (ratings not filled in?)"}
            continue

        a_vals = [p[0] for p in pairs]
        b_vals = [p[1] for p in pairs]
        mean_diff = sum(a - b for a, b in pairs) / len(pairs)

        entry = {"n": len(pairs), "mean_A": sum(a_vals) / len(a_vals), "mean_B": sum(b_vals) / len(b_vals),
                 "mean_diff_A_minus_B": mean_diff}
        try:
            from scipy import stats
            if len(pairs) >= 6 and any(a != b for a, b in pairs):
                stat, p_value = stats.wilcoxon(a_vals, b_vals)
                entry["wilcoxon_p"] = float(p_value)
                entry["significant_at_0.05"] = bool(p_value < 0.05)
            else:
                entry["note"] = "too few paired samples (or all-tied) for a meaningful Wilcoxon test"
        except ImportError:
            entry["note"] = "scipy not installed -- only mean difference reported"
        results[base_metric] = entry

    return results


def print_report(results: Dict, label: str):
    print(f"\n  -- {label} --")
    for metric, entry in results.items():
        if entry.get("n", 0) == 0:
            print(f"    {metric}: {entry.get('note', 'no data')}")
            continue
        line = f"    {metric}: A={entry['mean_A']:.4f} B={entry['mean_B']:.4f} " \
               f"(A-B={entry['mean_diff_A_minus_B']:+.4f}, n={entry['n']})"
        if "wilcoxon_p" in entry:
            line += f" p={entry['wilcoxon_p']:.4f} ({'significant' if entry['significant_at_0.05'] else 'not significant'})"
        elif "note" in entry:
            line += f" [{entry['note']}]"
        print(line)

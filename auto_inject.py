"""
Auto episode injection: automatically decide, from incoming context, whether
to create a new episode or refine an existing one -- instead of a human
manually calling encode_episode()/train_episode() for every new piece of
text.

Two decisions per incoming context:

1. NOVELTY CHECK: how strongly does this text resonate with each existing
   episode, calibrated against each episode's ambient baseline (same
   calibration as episodic_memory.compute_resonance_baseline / the
   is_saddle fix)? If nothing resonates above `novelty_threshold`, the
   context represents a genuinely new cognitive mode -- auto-create a new
   episode from it.

2. REFINEMENT: if the context DOES resonate strongly with an existing
   episode, treat that as "the same episode, more of it" -- refine that
   episode's LoRA weights with a few extra epochs on the new text (a form
   of online/incremental adaptation) rather than creating a near-duplicate
   episode. This is the "thought refinement" loop: episodes sharpen over
   repeated exposure to related context instead of only being fixed at
   creation time.

Every injection decision is logged (append-only, in memory + optionally to
a Journal) so the sequence of auto-created/refined episodes is inspectable.
"""
import re
import time
from typing import Dict, List, Optional

import torch


def _auto_name(text: str, existing_names: List[str]) -> str:
    """Derives a short episode name from the text's first few content words
    (no external LLM call available to summarize it), disambiguating
    against existing names with a numeric suffix if needed."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    stop = {"the", "a", "an", "of", "and", "to", "in", "is", "was", "for", "on", "with", "as", "by", "at"}
    content = [w for w in words if w not in stop][:3]
    base = "_".join(content) if content else "episode"
    name = base
    n = 1
    while name in existing_names:
        n += 1
        name = f"{base}_{n}"
    return name


class AutoEpisodeInjector:
    """Wraps an EpisodicMemorySystem + tokenizer, tracking a resonance
    baseline (recomputed lazily whenever the episode set changes) and an
    injection log."""

    def __init__(self, system, tokenizer, device: str = "cuda",
                 novelty_threshold: float = 0.25, refine_threshold: float = 0.5,
                 min_self_resonance: float = 1e-3,
                 min_tokens: int = 8, encode_num_epochs: int = 60, encode_lr: float = 1e-3,
                 refine_num_epochs: int = 15, refine_lr: float = 5e-4,
                 neutral_reference_text: str = "The nature of things, considered in general terms."):
        self.system = system
        self.tokenizer = tokenizer
        self.device = device
        # Both thresholds are FRACTIONS of an episode's own self-resonance, not
        # raw resonance magnitudes -- see _ensure_self_scores for why absolute
        # numbers silently stop working when the base model changes.
        self.novelty_threshold = novelty_threshold
        self.refine_threshold = refine_threshold
        self.min_self_resonance = min_self_resonance
        self.min_tokens = min_tokens
        self.encode_num_epochs = encode_num_epochs
        self.encode_lr = encode_lr
        self.refine_num_epochs = refine_num_epochs
        self.refine_lr = refine_lr
        # A FIXED, content-agnostic reference text for baseline calibration.
        # Must NOT be derived from the incoming context being classified --
        # that was a real bug in an earlier version (neutral_reference
        # defaulted to context_text itself, so the baseline was always
        # measured on the very text being judged, collapsing every
        # calibrated score to ~0 and making every observation register as
        # "novel" regardless of actual content -- confirmed on gpt2-large,
        # where both a near-duplicate-of-legal and a genuinely novel text
        # both scored nearest_score=0.0 and were both "created" instead of
        # one being correctly "refined").
        self.neutral_reference_ids = torch.tensor(tokenizer.encode(neutral_reference_text), dtype=torch.long)

        self.episode_names: List[str] = []
        self.episode_idx: Dict[str, int] = {}
        self.episode_texts: Dict[str, str] = {}
        self._baseline: Optional[torch.Tensor] = None
        self._self_scores: Optional[torch.Tensor] = None
        self.log: List[Dict] = []

    def seed(self, name: str, text: str):
        """Registers an already-existing episode (e.g. one of demo.py's
        defaults) so the injector's bookkeeping and baseline calibration
        stay consistent with the live system."""
        idx = next((m["idx"] for m in self.system.episodes_metadata if m["name"] == name), None)
        if idx is None:
            raise ValueError(f"'{name}' is not an encoded episode on this system yet.")
        self.episode_names.append(name)
        self.episode_idx[name] = idx
        self.episode_texts[name] = text
        self._baseline = None

    def _resonance_against_all(self, text_ids: torch.Tensor) -> torch.Tensor:
        """Mean per-episode resonance over every position of `text_ids`
        (same computation as compute_resonance_baseline, but for the
        incoming context rather than a neutral reference)."""
        device = next(self.system.parameters()).device
        captured = {}

        def make_hook(idx):
            def hook(module, inp, out):
                res = module.compute_all_resonances(inp[0])
                captured[idx] = res[0].mean(dim=0)
            return hook

        hooks = [self.system.episodic_layers[str(idx)].register_forward_hook(make_hook(idx))
                 for idx in self.system.layer_indices]
        with torch.no_grad():
            _ = self.system.base_model(text_ids.unsqueeze(0).to(device))
        for h in hooks:
            h.remove()

        stacked = torch.stack(list(captured.values()), dim=0)
        return stacked.mean(dim=0).mean(dim=-1)  # (num_episodes,)

    def _ensure_baseline(self):
        """Recomputes the baseline (on the FIXED neutral reference text,
        never on the context being classified) only when stale -- i.e. the
        first call, or after the episode set has changed."""
        if self._baseline is None and self.episode_names:
            self._baseline = self.system.compute_resonance_baseline(self.neutral_reference_ids)
            self._self_scores = None

    def _ensure_self_scores(self):
        """Each episode's calibrated resonance against ITS OWN training text:
        the ceiling of what a perfect match to that episode can score.

        Scores are compared against this rather than against fixed numbers
        because calibrated resonance has no absolute scale -- it depends on
        the base model, the episode count and how long each episode trained.
        On gpt2-large a near-duplicate of the legal episode scored 0.17 and
        was correctly refined; the identical comparison on gpt2 (what a free
        CPU deployment runs) scored 0.0095, fell under a fixed 0.15
        threshold, and created a redundant voice instead. Absolute thresholds
        silently turn this class into 'always create, never refine' on any
        model smaller than the one they were tuned on."""
        if getattr(self, "_self_scores", None) is not None:
            return
        scores = []
        for i, name in enumerate(self.episode_names):
            ids = torch.tensor(self.tokenizer.encode(self.episode_texts[name]), dtype=torch.long)
            scores.append(float((self._resonance_against_all(ids) - self._baseline)[i].item()))
        self._self_scores = torch.tensor(scores)

    def observe(self, context_text: str) -> Dict:
        """Processes one incoming piece of context: decides new-episode vs.
        refine-existing vs. skip (too short / too similar to skip
        refining), acts on that decision, and returns a log entry describing
        what happened."""
        context_ids = torch.tensor(self.tokenizer.encode(context_text), dtype=torch.long)

        if context_ids.numel() < self.min_tokens:
            entry = {"action": "skipped", "reason": "too short", "text": context_text[:80],
                      "timestamp": time.time()}
            self.log.append(entry)
            return entry

        if not self.episode_names:
            entry = self._create_episode(context_text, context_ids)
            self.log.append(entry)
            return entry

        self._ensure_baseline()
        self._ensure_self_scores()
        raw_resonance = self._resonance_against_all(context_ids)
        calibrated = raw_resonance - self._baseline
        best_idx = int(torch.argmax(calibrated).item())
        best_name = self.episode_names[best_idx]
        # Fraction of the best-matching episode's OWN self-resonance that this
        # text reaches: 1.0 means "resonates as strongly as that episode's own
        # training text", 0 means "no more than neutral prose". Scale-free, so
        # the same thresholds hold from gpt2 up to gpt2-large.
        ceiling = float(self._self_scores[best_idx].item())
        best_score = float(calibrated[best_idx].item())

        # A non-positive ceiling means the episode's own training text does not
        # resonate with its own key any more than neutral prose does -- the
        # signal this class routes on carries no information, so every verdict
        # would be noise. Measured on gpt2 (124M): ceiling came out at -0.0007
        # and a near-duplicate, an unrelated myth and a recipe all scored
        # within 0.002 of each other, with the sign flipping between runs. The
        # same comparison on gpt2-large separates by ~12x. Refusing to act is
        # the only honest option: silently creating or refining on noise
        # corrupts the voice set in a way the user cannot see.
        if ceiling <= self.min_self_resonance:
            entry = {"action": "skipped",
                     "reason": "resonance signal too weak to classify on this base model "
                               f"(self-resonance {ceiling:+.4f} <= {self.min_self_resonance})",
                     "best_match": best_name, "text": context_text[:80], "timestamp": time.time()}
            self.log.append(entry)
            return entry

        match = best_score / ceiling

        if match > self.refine_threshold:
            entry = self._refine_episode(best_name, context_text, context_ids, match)
        elif match < self.novelty_threshold:
            entry = self._create_episode(context_text, context_ids, best_match=best_name, best_score=match)
        else:
            entry = {"action": "skipped", "reason": "ambiguous (between novel and a refinement match)",
                      "best_match": best_name, "score": round(match, 4),
                      "text": context_text[:80], "timestamp": time.time()}
        self.log.append(entry)
        return entry

    def _create_episode(self, text: str, token_ids: torch.Tensor,
                         best_match: Optional[str] = None, best_score: Optional[float] = None) -> Dict:
        name = _auto_name(text, self.episode_names)
        idx = self.system.encode_episode(token_ids, name=name)
        self.system.train_episode(token_ids, idx, num_epochs=self.encode_num_epochs,
                                   lr=self.encode_lr, device=self.device)
        self.episode_names.append(name)
        self.episode_idx[name] = idx
        self.episode_texts[name] = text
        self._baseline = None  # stale -- episode set changed
        return {
            "action": "created", "episode": name, "flat_idx": idx,
            "nearest_existing": best_match, "nearest_score": round(best_score, 4) if best_score is not None else None,
            "text": text[:80], "timestamp": time.time(),
        }

    def _refine_episode(self, name: str, new_text: str, new_ids: torch.Tensor, score: float) -> Dict:
        """Incrementally fine-tunes an existing episode's LoRA weights on
        additional context that strongly resonates with it -- fewer epochs
        and a lower lr than initial encoding, since this is a nudge, not a
        from-scratch fit. Combines the episode's accumulated text for
        logging (the training itself only sees the new text, since
        re-running k-means/training on the concatenation would risk
        destabilizing what the episode already learned)."""
        idx = self.episode_idx[name]
        self.system.train_episode(new_ids, idx, num_epochs=self.refine_num_epochs,
                                   lr=self.refine_lr, device=self.device)
        self.episode_texts[name] = self.episode_texts.get(name, "") + " " + new_text
        self._self_scores = None  # stale: this episode's weights and text both changed
        return {
            "action": "refined", "episode": name, "flat_idx": idx, "resonance_score": round(score, 4),
            "text": new_text[:80], "timestamp": time.time(),
        }

    def summary(self) -> str:
        lines = [f"Episodes ({len(self.episode_names)}): {self.episode_names}", "Recent activity:"]
        for entry in self.log[-10:]:
            if entry["action"] == "created":
                lines.append(f"  + created '{entry['episode']}' (nearest existing: "
                              f"{entry['nearest_existing']} @ {entry['nearest_score']})")
            elif entry["action"] == "refined":
                lines.append(f"  ~ refined '{entry['episode']}' (score {entry['resonance_score']})")
            else:
                lines.append(f"  - skipped: {entry.get('reason')}")
        return "\n".join(lines)

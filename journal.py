"""
Dream Journal: persistent SQLite log of the Episodic Memory Hallucinator's
own generations, so its cognitive landscape can be queried after the fact
instead of only eyeballed in a terminal scrollback.

Schema (extends the originally proposed one with columns needed to actually
answer the three example queries below -- episode_a/episode_b/novelty on
`generations`, and a `sleep_cycles` table, since the minimal schema had no
way to answer "which episode pairs produce the most novel bigrams" or "did
sleep improve perplexity" on its own):

    generations(id, timestamp, prompt, output, alphas, temperature,
                avg_perplexity, dominant_episode, episode_a, episode_b,
                novelty, resonance_entropy, is_saddle)
    proto_modes(id, generation_id, layer_idx, hidden_state, base_weight_delta)
    sleep_cycles(id, timestamp, episode_name, pre_perplexity, post_perplexity)

Example queries this enables:
    - "Show me the 10 most coherent saddle states ever generated."
        -> query_top_saddles(journal)
    - "Which episode pairs produce the most novel bigrams?"
        -> query_novel_episode_pairs(journal)
    - "Has the base model's legal perplexity improved over sleep cycles?"
        -> query_sleep_improvement(journal, episode_name="legal")
"""
import io
import json
import sqlite3
import time
from typing import Dict, List, Optional

import math
import torch

SCHEMA = """
CREATE TABLE IF NOT EXISTS generations (
    id INTEGER PRIMARY KEY,
    timestamp REAL,
    prompt TEXT,
    output TEXT,
    alphas TEXT,             -- JSON array
    temperature REAL,
    avg_perplexity REAL,
    dominant_episode TEXT,
    episode_a TEXT,          -- populated for blended/saddle generations
    episode_b TEXT,
    novelty REAL,            -- fraction of novel n-grams, if measured
    resonance_entropy REAL,  -- H(mean per-episode resonance)
    is_saddle BOOLEAN        -- runner-up episode resonates comparably to the winner
);

CREATE TABLE IF NOT EXISTS proto_modes (
    id INTEGER PRIMARY KEY,
    generation_id INTEGER,
    layer_idx INTEGER,
    hidden_state BLOB,        -- serialized tensor (torch.save to bytes)
    base_weight_delta BLOB,   -- serialized PCA subspace / delta_W
    FOREIGN KEY(generation_id) REFERENCES generations(id)
);

CREATE TABLE IF NOT EXISTS sleep_cycles (
    id INTEGER PRIMARY KEY,
    timestamp REAL,
    episode_name TEXT,
    pre_perplexity REAL,
    post_perplexity REAL
);
"""


def _tensor_to_blob(t: torch.Tensor) -> bytes:
    buf = io.BytesIO()
    torch.save(t.detach().cpu(), buf)
    return buf.getvalue()


def _blob_to_tensor(blob: bytes) -> torch.Tensor:
    buf = io.BytesIO(blob)
    return torch.load(buf)


class Journal:
    """Wraps a SQLite connection. Use as a context manager or call close()."""

    def __init__(self, db_path: str = "journal.db"):
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.conn.close()

    def log_generation(self, prompt: str, output: str, alphas: List[float], temperature: float,
                        avg_perplexity: float, dominant_episode: str,
                        episode_a: Optional[str] = None, episode_b: Optional[str] = None,
                        novelty: Optional[float] = None, resonance_entropy: Optional[float] = None,
                        is_saddle: bool = False, timestamp: Optional[float] = None) -> int:
        cur = self.conn.execute(
            """INSERT INTO generations
               (timestamp, prompt, output, alphas, temperature, avg_perplexity,
                dominant_episode, episode_a, episode_b, novelty, resonance_entropy, is_saddle)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (timestamp if timestamp is not None else time.time(), prompt, output,
             json.dumps(alphas), temperature, avg_perplexity, dominant_episode,
             episode_a, episode_b, novelty, resonance_entropy, bool(is_saddle)),
        )
        self.conn.commit()
        return cur.lastrowid

    def log_proto_mode(self, generation_id: int, layer_idx: int,
                        hidden_state: Optional[torch.Tensor] = None,
                        base_weight_delta: Optional[torch.Tensor] = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO proto_modes (generation_id, layer_idx, hidden_state, base_weight_delta) VALUES (?, ?, ?, ?)",
            (generation_id, layer_idx,
             _tensor_to_blob(hidden_state) if hidden_state is not None else None,
             _tensor_to_blob(base_weight_delta) if base_weight_delta is not None else None),
        )
        self.conn.commit()
        return cur.lastrowid

    def log_sleep_cycle(self, episode_name: str, pre_perplexity: float, post_perplexity: float,
                         timestamp: Optional[float] = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO sleep_cycles (timestamp, episode_name, pre_perplexity, post_perplexity) VALUES (?, ?, ?, ?)",
            (timestamp if timestamp is not None else time.time(), episode_name, pre_perplexity, post_perplexity),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_proto_mode_tensors(self, proto_mode_id: int) -> Dict[str, Optional[torch.Tensor]]:
        row = self.conn.execute(
            "SELECT hidden_state, base_weight_delta FROM proto_modes WHERE id = ?", (proto_mode_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"No proto_mode with id {proto_mode_id}")
        hidden_state, base_weight_delta = row
        return {
            "hidden_state": _blob_to_tensor(hidden_state) if hidden_state is not None else None,
            "base_weight_delta": _blob_to_tensor(base_weight_delta) if base_weight_delta is not None else None,
        }

    # -- queries -----------------------------------------------------

    def query_top_saddles(self, limit: int = 10) -> List[sqlite3.Row]:
        """The most coherent saddle states ever generated (is_saddle=1,
        lowest perplexity first)."""
        self.conn.row_factory = sqlite3.Row
        rows = self.conn.execute(
            """SELECT * FROM generations WHERE is_saddle = 1
               ORDER BY avg_perplexity ASC LIMIT ?""",
            (limit,),
        ).fetchall()
        self.conn.row_factory = None
        return rows

    def query_novel_episode_pairs(self) -> List[sqlite3.Row]:
        """Which (episode_a, episode_b) pairs produce the most novel
        bigrams on average, among generations where novelty was measured."""
        self.conn.row_factory = sqlite3.Row
        rows = self.conn.execute(
            """SELECT episode_a, episode_b, AVG(novelty) AS avg_novelty, COUNT(*) AS n
               FROM generations
               WHERE episode_a IS NOT NULL AND episode_b IS NOT NULL AND novelty IS NOT NULL
               GROUP BY episode_a, episode_b
               ORDER BY avg_novelty DESC"""
        ).fetchall()
        self.conn.row_factory = None
        return rows

    def query_sleep_improvement(self, episode_name: Optional[str] = None) -> List[sqlite3.Row]:
        """Per sleep cycle, did post-sleep perplexity on the given episode's
        text improve (decrease) relative to pre-sleep?"""
        self.conn.row_factory = sqlite3.Row
        if episode_name is not None:
            rows = self.conn.execute(
                """SELECT *, (pre_perplexity - post_perplexity) AS improvement
                   FROM sleep_cycles WHERE episode_name = ? ORDER BY timestamp ASC""",
                (episode_name,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """SELECT *, (pre_perplexity - post_perplexity) AS improvement
                   FROM sleep_cycles ORDER BY timestamp ASC"""
            ).fetchall()
        self.conn.row_factory = None
        return rows

    def plot_cognitive_map(self, out_path: str = "cognitive_map.png") -> str:
        """Scatter plot: x = alpha balance (alphas[0] - alphas[1], assumes
        >=2 episodes), y = resonance_entropy, color = is_saddle, size =
        inverse perplexity (more coherent = bigger point). Saved to
        `out_path` (matplotlib's Agg backend, so this works headless on
        Colab without a display). Returns the path."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = self.conn.execute(
            "SELECT alphas, resonance_entropy, is_saddle, avg_perplexity FROM generations "
            "WHERE resonance_entropy IS NOT NULL AND alphas IS NOT NULL"
        ).fetchall()
        if not rows:
            raise ValueError("No generations with resonance_entropy logged yet -- nothing to plot.")

        xs, ys, colors, sizes = [], [], [], []
        for alphas_json, entropy, is_saddle, ppl in rows:
            alphas = json.loads(alphas_json)
            x = (alphas[0] - alphas[1]) if len(alphas) >= 2 else 0.0
            xs.append(x)
            ys.append(entropy)
            colors.append("crimson" if is_saddle else "steelblue")
            ppl = ppl if ppl and ppl > 0 else 1.0
            sizes.append(max(10.0, 200.0 / ppl))

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(xs, ys, c=colors, s=sizes, alpha=0.7, edgecolors="black", linewidths=0.3)
        ax.set_xlabel("alpha balance (episode A <- 0 -> episode B)")
        ax.set_ylabel("resonance entropy")
        ax.set_title("Cognitive map: episode blend vs. resonance entropy\n(red = saddle, size = coherence)")
        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return out_path


@torch.no_grad()
def is_saddle_from_resonance(calibrated: torch.Tensor, saddle_ratio: float = 0.5) -> bool:
    """Is this a saddle -- two episodes genuinely resonating at once?

    Scale-free on purpose: it asks whether the runner-up resonates COMPARABLY
    to the winner, not whether it clears some absolute number. Calibrated
    resonance magnitudes depend on the base model and the episode set (~0.01
    to 0.07 on gpt2-large), and the fixed 0.05 margin this replaced flipped
    the whole journal between 7 saddles and 0 across otherwise identical runs.
    """
    vals, _ = torch.sort(calibrated, descending=True)
    return bool(vals.numel() > 1 and vals[0] > 0 and vals[1] > saddle_ratio * vals[0])


def compute_generation_metrics(system, tokenizer, generated: torch.Tensor, prompt_len: int,
                                alphas: List[float], temperature: float,
                                episode_names: List[str],
                                resonance_baseline: Optional[torch.Tensor] = None,
                                saddle_ratio: float = 0.5) -> Dict:
    """Computes the metrics needed for log_generation() from a finished
    generation: avg_perplexity (under the given alphas), resonance_entropy
    and is_saddle (from the model's own resonance signal at the final
    position), and dominant_episode (highest alpha).

    is_saddle uses CALIBRATED resonance (raw - resonance_baseline) when a
    baseline is supplied -- see EpisodicMemorySystem.compute_resonance_baseline
    for why: raw cosine-similarity resonance isn't guaranteed comparable
    across episodes, so a fixed absolute threshold (the pre-calibration
    behavior below, kept as a fallback) can systematically favor whichever
    episode's key has the highest ambient similarity regardless of actual
    content relevance -- observed on a larger base model as is_saddle never
    firing despite genuinely blended generations."""
    device = next(system.parameters()).device
    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].set_alphas(alphas)
    gen_dev = generated.to(device)

    outputs = system.base_model(gen_dev.unsqueeze(0))
    logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
    log_probs = torch.log_softmax(logits[0, :-1], dim=-1)
    targets = gen_dev[1:]
    mean_nll = -log_probs.gather(1, targets.unsqueeze(1)).mean().item()
    avg_perplexity = float(torch.exp(torch.tensor(mean_nll)))

    # Averaged over the generation, not just its last token: this metric
    # summarizes a finished text, and a one-token snapshot is too noisy
    # for that (it swung the journal between 4 saddles and 0 across runs).
    resonance = system._resonance_features(gen_dev, last_only=False)
    per_episode = resonance.view(len(episode_names), system.num_modes).mean(dim=-1)

    # Raw cosine-similarity resonance across episodes clusters tightly
    # together (typically within a few hundredths), so softmax(per_episode)
    # on the raw values is always near-uniform regardless of which episode
    # actually dominates -- entropy silently saturates at ln(num_episodes)
    # every time instead of tracking the blend. Calibrating against the
    # per-episode baseline (as is_saddle already does below) and sharpening
    # with a small temperature makes softmax
    # actually sensitive to the differences that matter here.
    entropy_temperature = 0.05
    if resonance_baseline is not None:
        calibrated = per_episode - resonance_baseline.to(per_episode.device)
    else:
        calibrated = per_episode - per_episode.mean()
    probs = torch.softmax(calibrated / entropy_temperature, dim=-1)
    resonance_entropy = float(-(probs * (probs + 1e-9).log()).sum())

    # A fusion needs at least two voices actually switched on. Resonance alone
    # cannot tell you that: it is measured from hidden states and is blind to
    # the alphas, so a pure {"manual": 1.0} generation was being reported as
    # "true fusion detected: yes" purely because two keys happened to sit close
    # together. Whatever the resonance says, one voice at full weight is not a
    # blend.
    blended = sum(1 for a in alphas if a > 0.05) >= 2
    if resonance_baseline is not None:
        is_saddle = blended and is_saddle_from_resonance(calibrated, saddle_ratio)
    else:
        sorted_vals, _ = torch.sort(per_episode, descending=True)
        is_saddle = blended and bool(sorted_vals.numel() > 1
                                     and sorted_vals[0] > 0.3 and sorted_vals[1] > 0.3)
    dominant_episode = episode_names[int(torch.argmax(per_episode).item())]

    # Context the raw entropy number cannot carry on its own: its own ceiling,
    # and whether ANY voice is actually engaging this prompt. Without these a
    # report can show entropy pinned at its maximum right next to
    # is_saddle=False and look self-contradictory, when the real situation is
    # "every voice is equally uninvolved" -- see playground's blend report.
    sorted_cal, _ = torch.sort(calibrated, descending=True)
    return {
        "avg_perplexity": avg_perplexity,
        "resonance_entropy": resonance_entropy,
        "resonance_entropy_max": math.log(max(len(episode_names), 2)),
        "voices_above_baseline": int((calibrated > 0).sum().item()),
        "runner_up_ratio": float(sorted_cal[1] / sorted_cal[0]) if sorted_cal[0] > 1e-9 else 0.0,
        "is_saddle": is_saddle,
        "dominant_episode": dominant_episode,
    }

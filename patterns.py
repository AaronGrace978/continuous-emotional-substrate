"""Small, local word-association experiments. No model calls or generated memories."""

from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
import json
import re

from memory_store import keywords


def terms(content):
    # Desktop enclaves contain both speakers. Only the user's excerpt is evidence.
    text = re.sub(r"^\s*User said:\s*", "", content, flags=re.I)
    text = re.split(r"\|\s*I replied:", text, maxsplit=1, flags=re.I)[0]
    words = keywords(text[:512])
    return frozenset(sorted(w for w in words if w.isalpha() and 3 <= len(w) <= 24)[:32])


@dataclass(frozen=True)
class Trial:
    cue: str
    target: str
    together: int
    cues: int
    targets: int
    sample: int
    sources: list
    remaining: int = 12


class PatternTracker:
    """Test one prospective association at a time. Call under the substrate lock."""

    WINDOW = 64
    KEY = "word_trials_v1"

    def __init__(self, store):
        self.store = store
        self.history = deque(((row["id"], terms(row["content"]))
                              for row in store.recent_user_messages(self.WINDOW)), maxlen=self.WINDOW)
        saved = json.loads(store.get_meta(self.KEY, "{}"))
        self.pending = Trial(**saved["pending"]) if saved.get("pending") else None
        self.last = saved.get("last")
        self.hits = saved.get("hits", 0)
        self.misses = saved.get("misses", 0)
        self.examined = saved.get("examined")

    def snapshot(self):
        return dict(pending=asdict(self.pending) if self.pending else None,
                    last=self.last, hits=self.hits, misses=self.misses)

    def _save(self):
        self.store.set_meta(self.KEY, json.dumps(dict(self.snapshot(), examined=self.examined)))

    def observe(self, mem_id, content):
        """Score only future evidence. Return novelty and whether a forecast failed."""
        words = terms(content)
        seen = set().union(*(w for _, w in self.history))
        novelty = len(words - seen) / len(words) if words else None
        self.history.append((mem_id, words))
        trial = self.pending
        if not trial:
            return novelty, False
        missed = False
        if trial.cue in words:
            missed = trial.target not in words
            self.hits += int(not missed)
            self.misses += int(missed)
            outcome = "miss" if missed else "hit"
        elif trial.remaining == 1:
            outcome = "expired"
        else:
            self.pending = replace(trial, remaining=trial.remaining - 1)
            self._save()
            return novelty, False
        self.last = dict(cue=trial.cue, target=trial.target, outcome=outcome, checked_on=mem_id)
        self.pending = None
        self._save()
        return novelty, missed

    def explore(self):
        """Rank repeated pairs by smoothed conditional frequency minus base rate."""
        if self.pending or not self.history or self.examined == self.history[-1][0]:
            return self.pending
        self.examined, latest = self.history[-1]
        sample = len(self.history)
        counts = Counter(w for _, words in self.history for w in words)
        best = (0, 0)
        for cue in sorted(latest):
            if counts[cue] < 2:
                continue
            rows = [(mid, ws) for mid, ws in self.history if cue in ws]
            paired = Counter(w for _, ws in rows for w in ws if w != cue)
            for target, together in sorted(paired.items()):
                if together < 2 or together * sample <= counts[target] * counts[cue]:
                    continue
                gain = (together + 1) / (counts[cue] + 2) - counts[target] / sample
                if gain > 0 and (gain, together) > best:
                    sources = [mid for mid, ws in rows if target in ws][-3:]
                    self.pending = Trial(cue, target, together, counts[cue],
                                         counts[target], sample, sources)
                    best = (gain, together)
        if self.pending:
            self._save()
        return self.pending

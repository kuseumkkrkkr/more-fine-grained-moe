"""Synthetic, standard-library demonstration. No training, real I/O, or TPU."""
from collections import OrderedDict
from dataclasses import asdict, dataclass
from enum import Enum
import json
import math


class Action(str, Enum):
    KEEP = "keep"
    REPLACE = "replace"
    ADD = "add"
    STOP = "stop"


@dataclass(frozen=True)
class Decision:
    action: Action
    expert: str | None = None
    remove: str | None = None


@dataclass(frozen=True)
class Expert:
    matrix: tuple[tuple[float, ...], ...]
    size: int

    def run(self, context):
        return tuple(sum(a * b for a, b in zip(row, context, strict=True))
                     for row in self.matrix)


@dataclass(frozen=True)
class Budget:
    calls: int
    transfers: int
    resident: int

    def __post_init__(self):
        if min(self.calls, self.transfers, self.resident) < 0:
            raise ValueError("budgets must be nonnegative")


class Runtime:
    """One simulated LRU cache: a miss charges expert bytes exactly once."""

    def __init__(self, experts, budget, warm=()):
        self.experts = experts
        self.budget = budget
        self.cache = OrderedDict.fromkeys(warm)
        self.calls = self.transferred = self.hits = self.evictions = 0
        if any(expert.size <= 0 for expert in experts.values()):
            raise ValueError("expert sizes must be positive")
        if self.resident > budget.resident:
            raise ValueError("invalid initial cache")

    @property
    def resident(self):
        return sum(self.experts[name].size for name in self.cache)

    def transfer_cost(self, name):
        return 0 if name in self.cache else self.experts[name].size

    def permits(self, name):
        expert = self.experts[name]
        return (self.calls < self.budget.calls
                and expert.size <= self.budget.resident
                and self.transferred + self.transfer_cost(name) <= self.budget.transfers)

    def run(self, name, context):
        if not self.permits(name):
            raise ValueError(f"execution budget exceeded: {name}")
        if name in self.cache:
            self.hits += 1
            self.cache.move_to_end(name)
        else:
            size = self.experts[name].size
            while self.resident + size > self.budget.resident:
                self.cache.popitem(last=False)
                self.evictions += 1
            self.cache[name] = None
            self.transferred += size
        self.calls += 1
        return self.experts[name].run(context)


@dataclass(frozen=True)
class View:
    context: tuple[float, ...]
    selected: tuple[str, ...]
    feasible: tuple[str, ...]
    transfer_costs: tuple[tuple[str, int], ...]


class HeuristicRouter:
    """Action-only toy policy. It never receives a vocabulary or token labels."""

    def choose(self, view):
        scores = {"a": view.context[0], "b": view.context[1]}
        pending = [name for name in view.feasible if name not in view.selected]
        if not pending:
            return Decision(Action.KEEP if view.selected else Action.STOP)
        costs = dict(view.transfer_costs)
        name = max(pending, key=lambda key: (scores[key] - costs[key] / 1000, key))
        if not view.selected:
            return Decision(Action.ADD, name)
        if scores[name] >= 0.75:
            return Decision(Action.ADD, name)
        return Decision(Action.STOP)


class FixedRouter:
    def __init__(self, name):
        self.name = name

    def choose(self, view):
        if self.name in view.feasible and not view.selected:
            return Decision(Action.ADD, self.name)
        return Decision(Action.STOP)


class Projection:
    """Vocabulary lives only here. Projection is illustrative, not an LLM."""

    def __init__(self, vocab):
        self.vocab = tuple(vocab)
        if not self.vocab:
            raise ValueError("empty vocabulary")

    def predict(self, context, outputs):
        if len(context) != len(self.vocab):
            raise ValueError("context/projection size mismatch")
        denom = max(len(outputs), 1)
        logits = tuple(value + sum(out[i] for out in outputs) / denom
                       for i, value in enumerate(context))
        return self.vocab[max(range(len(logits)), key=logits.__getitem__)], logits


def simulate(context, policy, runtime, projection):
    outputs = {}
    trace = []
    # Every nonterminal decision spends one expert call, so this loop is bounded.
    while True:
        feasible = tuple(name for name in runtime.experts if runtime.permits(name))
        view = View(context, tuple(outputs), feasible,
                    tuple((name, runtime.transfer_cost(name)) for name in feasible))
        decision = policy.choose(view)
        action = decision.action
        trace.append(asdict(decision))
        if action in (Action.KEEP, Action.STOP):
            break
        if action not in (Action.ADD, Action.REPLACE) or decision.expert not in feasible:
            raise ValueError("invalid decision or expert exceeds budget")
        if decision.expert in outputs:
            raise ValueError("expert already selected")
        if action == Action.REPLACE:
            if decision.remove not in outputs:
                raise ValueError("replacement needs a selected expert")
            del outputs[decision.remove]
        elif decision.remove is not None:
            raise ValueError("ADD does not remove an expert")
        outputs[decision.expert] = runtime.run(decision.expert, context)
    token, logits = projection.predict(context, tuple(outputs.values()))
    return dict(token=token, logits=logits, selected=tuple(outputs), trace=trace,
                calls=runtime.calls, transfer_bytes=runtime.transferred,
                resident_bytes=runtime.resident, hits=runtime.hits,
                evictions=runtime.evictions)


def nll(logits, label):
    peak = max(logits)
    return peak + math.log(sum(math.exp(value - peak) for value in logits)) - logits[label]


EXPERTS = {
    "a": Expert(((1.0, 1.0), (-1.0, -1.0)), 16),
    "b": Expert(((-1.0, -1.0), (1.0, 1.0)), 16),
}
PROJECTION = Projection(("left", "right"))
FIXTURE = (((1.0, 0.25), 0), ((0.25, 1.0), 1))


def compare():
    # Same weights, context, cache policy/initial state, hard execution budget.
    budget = Budget(calls=1, transfers=16, resident=16)
    results = {}
    for name, policy in (("fixed", FixedRouter("a")), ("adaptive", HeuristicRouter())):
        rows = [simulate(context, policy, Runtime(EXPERTS, budget), PROJECTION)
                for context, _ in FIXTURE]
        results[name] = {
            "mean_fixture_nll": sum(nll(row["logits"], label)
                                    for row, (_, label) in zip(rows, FIXTURE, strict=True)) / len(rows),
            "rows": rows,
        }
    return results


def main():
    print(json.dumps({"synthetic_only": True, "comparison": compare()}, indent=2))


if __name__ == "__main__":
    main()

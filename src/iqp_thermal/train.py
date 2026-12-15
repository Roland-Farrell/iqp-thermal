"""Training protocol: separable warm start, entangled refinement, cooling between temperatures, selection and polishing.

Every update draws ``batch`` bitstrings from the latent distribution, evaluates their closed-form energies and takes one
Adam step on the free energy (:mod:`iqp_thermal.objective`).  For target inverse temperatures ``beta_1 < beta_2 < ...``:

1. **Separable stage.**  With all two-qubit gate angles frozen at zero, the state is cooled through
   ``separable_start`` and the targets up to the current one.  The best of the checkpoints at each temperature is kept.
2. **Entangled candidate.**  From the separable state at the same temperature all parameters are trained with a decreasing
   learning rate.  Of the separable and the entangled state the one with the lower free energy is kept.
3. **Cooling.**  The state selected at the previous target is cooled to the current one through intermediate temperatures
   ``bridge_step`` apart, then trained at the target.  (At the first target this is a second entangled leg.)
4. **Selection.**  The cooled state and the candidate of step 2 are compared with fresh draws.  If the cooled state lost by
   a resolved margin, one more leg is trained from the winner.
5. **Polish.**  Low-rate blocks are added until the free energy stops improving by more than ``resolution_per_spin``.
6. **Confirmation.**  The final parameters are evaluated with ``confirmation_groups`` fresh batches.

Every choice between candidates uses the free energy only, estimated from draws that were not used for training.
:meth:`Protocol.paper` holds the settings used for the results in the paper; :meth:`Protocol.quick` is a much lighter
schedule for tests and first experiments.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import latent
from .ansatz import Ansatz, Params, load_params, save_params
from .energy import EnergyModel
from .hamiltonian import SpinHamiltonian
from .objective import evaluate, make_evaluator, make_loss


@dataclass(frozen=True)
class Protocol:
    """All numbers of the training protocol.  Schedules are tuples of ``(updates, learning_rate)``."""

    batch: int = 1024                         # latent draws per update and per evaluation batch
    chunk: int = 400                          # updates between two checkpoints (each is scored with fresh draws)
    scan: int = 200                           # updates compiled into one block (must divide chunk)
    # --- step 1
    separable_start: tuple = (0.2, 0.4)       # inverse temperatures visited before the first target
    separable_schedule: tuple = ((1200, 0.03), (800, 0.005))
    separable_groups: int = 32
    # --- step 2
    entangled_schedule: tuple = ((3200, 0.01), (1600, 0.003), (1600, 0.001))
    # --- step 3
    leg_updates: int = 6400                   # updates of one cooling leg, bridges included
    bridge_step: float = 0.1                  # spacing of the intermediate inverse temperatures
    bridge_updates: int = 800                 # updates per intermediate temperature ...
    bridge_updates_many: int = 400            # ... or this many when there are more than `bridge_many` of them
    bridge_many: int = 5
    bridge_rate: float = 0.01
    leg_tail: tuple = ((800, 0.003), (800, 0.001))
    min_target_updates: int = 2000            # a leg must keep at least this many updates at the target
    # --- scoring and selection
    chunk_groups: int = 16                    # batches used to score a checkpoint
    selection_groups: int = 64                # batches used to compare candidates
    resolution_per_spin: float = 1e-4         # free-energy differences below this are not acted on
    # --- step 5
    polish_schedule: tuple = ((1200, 0.001),)
    polish_groups: int = 128
    max_polish_blocks: int = 8
    # --- step 6
    confirmation_groups: int = 256
    exact_up_to: int = 8                      # enumerate the latent distribution instead of sampling for n <= this

    def __post_init__(self):
        if self.chunk % self.scan:
            raise ValueError("scan must divide chunk")
        schedules = (self.separable_schedule, self.entangled_schedule, self.leg_tail, self.polish_schedule)
        counts = [u for s in schedules for u, _ in s] + [self.bridge_updates, self.bridge_updates_many, self.leg_updates]
        if any(u <= 0 or u % self.chunk for u in counts):
            raise ValueError("every number of updates must be a positive multiple of chunk")

    @classmethod
    def paper(cls) -> "Protocol":
        """Settings used for the results in the paper."""
        return cls()

    @classmethod
    def quick(cls) -> "Protocol":
        """About 16 times fewer latent draws than :meth:`paper`.  For tests and exploration, not for final numbers."""
        return cls(batch=256, chunk=100, scan=50,
                   separable_schedule=((300, 0.03), (200, 0.005)),
                   entangled_schedule=((800, 0.01), (400, 0.003), (400, 0.001)),
                   leg_updates=1600, bridge_updates=200, bridge_updates_many=100,
                   leg_tail=((200, 0.003), (200, 0.001)), min_target_updates=500,
                   chunk_groups=8, selection_groups=32, resolution_per_spin=1e-3,
                   polish_schedule=((300, 0.001),), polish_groups=64, max_polish_blocks=2, confirmation_groups=128)


@dataclass
class Point:
    """Result at one inverse temperature."""

    beta: float
    params: Params
    F: float                                  # variational free energy (total, not per spin)
    F_sem: float
    E: float
    S: float
    converged: bool                           # polishing stopped because the free energy no longer improved
    recovery_used: bool
    polish_blocks: int
    updates: int                              # training updates spent at this temperature after the warm start


def _key(seed: int, *labels) -> jax.Array:
    """Independent random stream for each (seed, labels)."""
    text = "|".join(str(x) for x in (seed,) + labels)
    return jax.random.PRNGKey(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))


def bridge_betas(start: float, target: float, step: float) -> list:
    """Intermediate inverse temperatures strictly between ``start`` and ``target``, at most ``step`` apart."""
    distance = abs(target - start)
    count = max(int(math.ceil(distance / step - 1e-9)) - 1, 0)
    return [float(round(start + (target - start) * k / (count + 1), 10)) for k in range(1, count + 1)]


class Trainer:
    """Compiled update and evaluation functions for one Hamiltonian and one ansatz layout.

    The high-level entry point is :func:`train`; the methods here are the building blocks (one training leg, one
    comparison of candidates) for users who want a different schedule.
    """

    def __init__(self, hamiltonian: SpinHamiltonian, ansatz: Ansatz | None = None, protocol: Protocol | None = None,
                 seed: int = 0, log=None):
        self.protocol = Protocol.paper() if protocol is None else protocol
        self.ansatz = Ansatz.from_hamiltonian(hamiltonian) if ansatz is None else ansatz
        self.model = EnergyModel(hamiltonian, self.ansatz)
        self.n, self.seed = hamiltonian.n, int(seed)
        self.log = (lambda message: None) if log is None else log
        self._evaluator = make_evaluator(self.model, self.protocol.batch)
        self._adam = optax.scale_by_adam()
        self._blocks = {}

    # ------------------------------------------------------------------ low level
    def _block(self, frozen: bool, separable: bool):
        """One compiled block of ``scan`` Adam updates.  ``frozen`` keeps the two-qubit gate angles fixed."""
        if (frozen, separable) in self._blocks:
            return self._blocks[frozen, separable]
        grad = jax.value_and_grad(make_loss(self.model, separable=separable), has_aux=True)
        batch, adam = self.protocol.batch, self._adam

        def update(carry, _, beta, rate):
            params, state, key = carry
            key, sub = jax.random.split(key)
            z = latent.sample(params.bias, params.weights, batch, sub)
            (_, aux), g = grad(params, z, beta)
            if frozen:
                g = g._replace(theta_xx=jnp.zeros_like(g.theta_xx))
            step, state = adam.update(g, state)
            step = jax.tree_util.tree_map(lambda u: -rate * u, step)
            if frozen:
                step = step._replace(theta_xx=jnp.zeros_like(step.theta_xx))
            params = jax.tree_util.tree_map(lambda p, u: p + u, params, step)
            return (params, state, key), jnp.stack(aux)

        @jax.jit
        def block(carry, beta, rate):
            carry, aux = jax.lax.scan(lambda c, x: update(c, x, beta, rate), carry, xs=None, length=self.protocol.scan)
            return carry, jnp.mean(aux, axis=0)

        self._blocks[frozen, separable] = block
        return block

    def init_optimizer(self, params: Params):
        return self._adam.init(params)

    def updates(self, params: Params, state, key, beta: float, rate: float, count: int, frozen: bool = False):
        """Run ``count`` Adam updates at fixed ``beta`` and learning rate; returns ``(params, state, key)``."""
        if count % self.protocol.scan:
            raise ValueError("count must be a multiple of protocol.scan")
        separable = frozen and bool(np.all(np.asarray(params.theta_xx) == 0))
        block = self._block(frozen, separable)
        carry = (params, state, key)
        for _ in range(count // self.protocol.scan):
            carry, _ = block(carry, jnp.asarray(float(beta)), jnp.asarray(float(rate)))
        params = carry[0]
        if not all(bool(jnp.all(jnp.isfinite(p))) for p in params):
            raise FloatingPointError("non-finite parameters during training")
        return carry

    def evaluate(self, params: Params, beta: float, key, groups: int) -> dict:
        return evaluate(self.model, params, beta, key, groups=groups, batch=self.protocol.batch,
                        exact_up_to=self.protocol.exact_up_to, evaluator=self._evaluator)

    # ------------------------------------------------------------------ one training leg
    def leg(self, params: Params, schedule, target: float, label: str, frozen: bool = False, groups: int | None = None,
            keep_initial: bool = True, reset_between_stages: bool = False):
        """Train along ``schedule = [(beta, updates, rate), ...]`` and return the best checkpoint for ``target``.

        After every ``chunk`` updates the state is scored at ``target`` with fresh draws (also while training at an
        intermediate temperature); the checkpoint with the lowest free energy is returned, the starting point included
        if ``keep_initial``.  Returns ``(params, score, trace)``.
        """
        proto = self.protocol
        groups = proto.chunk_groups if groups is None else groups
        chunks = [(stage, beta, rate) for stage, (beta, count, rate) in enumerate(schedule)
                  for _ in range(count // proto.chunk)]
        key = _key(self.seed, label, "train")
        best, best_score = params, None
        if keep_initial:
            best_score = self.evaluate(params, target, _key(self.seed, label, "start"), groups)
        state, trace = self.init_optimizer(params), []
        for index, (stage, beta, rate) in enumerate(chunks):
            if reset_between_stages and index and chunks[index - 1][0] != stage:
                state = self.init_optimizer(params)
            params, state, key = self.updates(params, state, key, beta, rate, proto.chunk, frozen=frozen)
            score = self.evaluate(params, target, _key(self.seed, label, "score", index), groups)
            trace.append(dict(updates=(index + 1) * proto.chunk, beta=beta, rate=rate, **score))
            if best_score is None or score["F"] < best_score["F"]:
                best, best_score = params, score
            self.log(f"  {label}: {(index + 1) * proto.chunk}/{len(chunks) * proto.chunk} updates, beta {beta:g}, "
                     f"rate {rate:g}, F/N at target {score['F'] / self.n:+.6f}")
        return best, best_score, trace

    def select(self, candidates: dict, beta: float, label: str):
        """Score every candidate with fresh draws; return ``(name, params, scores)`` of the lowest free energy."""
        scores = {name: self.evaluate(p, beta, _key(self.seed, label, "select", name), self.protocol.selection_groups)
                  for name, p in candidates.items()}
        name = min(scores, key=lambda k: scores[k]["F"])
        self.log(f"  {label}: " + ", ".join(f"{k} {v['F'] / self.n:+.6f}" for k, v in scores.items()) + f" -> {name}")
        return name, candidates[name], scores

    # ------------------------------------------------------------------ steps of the protocol
    def separable_chain(self, betas, init: Params | None = None) -> dict:
        """Step 1 for every target: ``{beta: params}`` of the separable states (two-qubit gate angles are zero)."""
        proto = self.protocol
        targets = sorted(float(b) for b in betas)
        support = sorted(set(b for b in proto.separable_start if b < targets[0]) | set(targets))
        params = self.ansatz.init_params(self.seed) if init is None else init
        params = params._replace(theta_xx=jnp.zeros_like(params.theta_xx))
        out = {}
        for beta in support:
            schedule = [(beta, count, rate) for count, rate in proto.separable_schedule]
            params, _, _ = self.leg(params, schedule, beta, f"separable beta={beta:g}", frozen=True,
                                    groups=proto.separable_groups, keep_initial=False, reset_between_stages=True)
            out[beta] = params
        return {b: out[b] for b in targets}

    def entangled_candidate(self, separable: Params, beta: float):
        """Step 2: train all parameters from the separable state; keep the better of the two."""
        schedule = [(beta, count, rate) for count, rate in self.protocol.entangled_schedule]
        trained, _, _ = self.leg(separable, schedule, beta, f"entangled beta={beta:g}")
        _, chosen, _ = self.select(dict(separable=separable, entangled=trained), beta, f"two-stage beta={beta:g}")
        return chosen

    def cooling_schedule(self, start: float, target: float) -> list:
        proto = self.protocol
        bridges = bridge_betas(start, target, proto.bridge_step)
        per_bridge = proto.bridge_updates if len(bridges) <= proto.bridge_many else proto.bridge_updates_many
        remaining = proto.leg_updates - len(bridges) * per_bridge
        tail = sum(count for count, _ in proto.leg_tail)
        if remaining < proto.min_target_updates or remaining <= tail:
            raise ValueError(f"cooling from beta={start:g} to beta={target:g} leaves too few updates at the target; "
                             "add an intermediate target temperature")
        return ([(b, per_bridge, proto.bridge_rate) for b in bridges] + [(target, remaining - tail, proto.bridge_rate)]
                + [(target, count, rate) for count, rate in proto.leg_tail])

    def polish(self, params: Params, beta: float):
        """Step 5: returns ``(params, converged, blocks)``."""
        proto, n = self.protocol, self.n
        schedule = [(beta, count, rate) for count, rate in proto.polish_schedule]
        candidates, current, converged = {"selected": params}, params, False
        for block in range(proto.max_polish_blocks):
            label = f"polish {block} beta={beta:g}"
            before = self.evaluate(current, beta, _key(self.seed, label, "before"), proto.polish_groups)
            trial, _, trace = self.leg(current, schedule, beta, label)
            after = self.evaluate(trial, beta, _key(self.seed, label, "after"), proto.polish_groups)
            gain = (before["F"] - after["F"]) / n
            sem = float(np.hypot(before["F_sem"], after["F_sem"])) / n
            trace_gain = (trace[0]["F"] - trace[-1]["F"]) / n
            trace_sem = float(np.hypot(trace[0]["F_sem"], trace[-1]["F_sem"])) / n
            converged = (gain <= max(proto.resolution_per_spin, 3 * sem) and sem <= proto.resolution_per_spin / 3
                         and trace_gain <= max(proto.resolution_per_spin, 3 * trace_sem))
            self.log(f"  {label}: gain per spin {gain:+.2e} +- {sem:.1e}" + (" (converged)" if converged else ""))
            candidates[f"polish {block}"] = current = trial
            if converged:
                break
        _, chosen, _ = self.select(candidates, beta, f"final beta={beta:g}")
        return chosen, converged, len(candidates) - 1

    def run(self, betas, init: Params | None = None, save_dir=None) -> dict:
        """The full protocol for increasing targets ``betas``; returns ``{beta: Point}``."""
        proto, n = self.protocol, self.n
        targets = [float(b) for b in betas]
        if not targets or min(targets) <= 0 or any(b <= a for a, b in zip(targets, targets[1:])):
            raise ValueError("betas must be positive and strictly increasing")
        save_dir = None if save_dir is None else Path(save_dir)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
        results, previous, separable = {}, None, None
        for beta in targets:
            path = None if save_dir is None else save_dir / f"beta_{beta:g}.npz"
            if path is not None and path.exists():
                results[beta] = previous = _load_point(path, self.ansatz)
                self.log(f"beta = {beta:g}: loaded {path}")
                continue
            start_time = time.time()
            self.log(f"beta = {beta:g}")
            if separable is None:
                separable = self.separable_chain(targets, init=init)
            candidate = self.entangled_candidate(separable[beta], beta)
            if previous is None:
                schedule = [(beta, count, rate) for count, rate in proto.entangled_schedule]
                start = candidate
            else:
                schedule = self.cooling_schedule(previous.beta, beta)
                start = previous.params
            cooled, _, _ = self.leg(start, schedule, beta, f"cooling beta={beta:g}")
            updates = sum(count for _, count, _ in schedule)
            pool = {"two-stage": candidate, "cooled": cooled}
            name, chosen, scores = self.select(pool, beta, f"selection beta={beta:g}")
            loss = (scores["cooled"]["F"] - scores[name]["F"]) / n
            loss_sem = float(np.hypot(scores["cooled"]["F_sem"], scores[name]["F_sem"])) / n
            recovery = loss > max(proto.resolution_per_spin, 3 * loss_sem)
            if recovery:
                schedule = [(beta, count, rate) for count, rate in proto.entangled_schedule]
                pool["recovered"], _, _ = self.leg(chosen, schedule, beta, f"recovery beta={beta:g}")
                updates += sum(count for _, count, _ in schedule)
                name, chosen, scores = self.select(pool, beta, f"selection after recovery beta={beta:g}")
            chosen, converged, blocks = self.polish(chosen, beta)
            updates += blocks * sum(count for count, _ in proto.polish_schedule)
            final = self.evaluate(chosen, beta, _key(self.seed, "confirmation", beta), proto.confirmation_groups)
            point = Point(beta, chosen, final["F"], final["F_sem"], final["E"], final["S"], bool(converged),
                          bool(recovery), blocks, updates)
            self.log(f"beta = {beta:g}: F/N = {point.F / n:+.6f} +- {point.F_sem / n:.1e}, E/N = {point.E / n:+.6f}, "
                     f"S/N = {point.S / n:.6f}, converged = {point.converged} [{time.time() - start_time:.0f} s]")
            if path is not None:
                _save_point(path, self.ansatz, point, proto)
            results[beta] = previous = point
        return results


def _save_point(path, ansatz: Ansatz, point: Point, protocol: Protocol) -> None:
    save_params(path, ansatz, point.params, beta=point.beta, F=point.F, F_sem=point.F_sem, E=point.E, S=point.S,
                converged=point.converged, recovery_used=point.recovery_used, polish_blocks=point.polish_blocks,
                updates=point.updates, protocol=repr(asdict(protocol)))


def _load_point(path, ansatz: Ansatz) -> Point:
    stored, params, extra = load_params(path)
    if stored != ansatz:
        raise ValueError(f"{path} was written for a different ansatz layout")
    return Point(float(extra["beta"]), params, float(extra["F"]), float(extra["F_sem"]), float(extra["E"]),
                 float(extra["S"]), bool(extra["converged"]), bool(extra["recovery_used"]), int(extra["polish_blocks"]),
                 int(extra["updates"]))


def train(hamiltonian: SpinHamiltonian, ansatz: Ansatz | None = None, betas=(1.0,), protocol: Protocol | None = None,
          seed: int = 0, verbose: bool = True, save_dir=None, init: Params | None = None) -> dict:
    """Train the ansatz for the Gibbs states of ``hamiltonian`` at the inverse temperatures ``betas``.

    Parameters
    ----------
    hamiltonian : the model.
    ansatz : circuit layout; by default one ``Rxx`` gate on every bond of the Hamiltonian.
    betas : strictly increasing inverse temperatures.  Each is trained from a separable warm start and by cooling the
        previous one; with the presets neighbouring targets can be at most 1.2 apart.
    protocol : :class:`Protocol`; default :meth:`Protocol.paper`.
    seed : seed of the initial parameters and of every random stream.
    save_dir : if given, one ``.npz`` per temperature is written there and reused when the call is repeated.

    Returns
    -------
    dict ``{beta: Point}`` with the trained parameters and the confirmed ``F``, ``E`` and ``S`` (totals, not per spin).
    """
    trainer = Trainer(hamiltonian, ansatz, protocol, seed, log=print if verbose else None)
    return trainer.run(betas, init=init, save_dir=save_dir)

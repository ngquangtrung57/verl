"""Entropy-aware token dropout logits processor (vLLM v1 API).

Two trigger modes are supported (selected by ``trigger_mode``):

- ``"high"`` (default): perturb where ``max_prob > top_prob_threshold``.
  Original behavior — break the model out of high-confidence ruts.
- ``"band"``: perturb where ``tau_low < max_prob < tau_high``. Targets
  medium-confidence "decision points" where alternatives are competitive.

When triggered, with probability ``perturb_prob`` mask the top-``drop_top_k``
tokens so the sampler is forced to pick from the remaining distribution.
Applied only to rollouts carrying
``SamplingParams.extra_args["rvrl_exploration"] = True``.

Configuration is global (per engine instance) and populated via
:func:`set_exploration_config` before vLLM engine construction by
``vllm_async_server.launch_server()``.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Optional

import torch

from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor,
    MoveDirectionality,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


_EXPLORATION_CFG: dict = {
    "enable": False,
    "trigger_mode": "high",        # "high" or "band"
    "top_prob_threshold": 0.9,     # used when trigger_mode == "high"
    "tau_low": 0.3,                # used when trigger_mode == "band"
    "tau_high": 0.7,               # used when trigger_mode == "band"
    "perturb_prob": 0.3,
    "drop_top_k": 1,
    "min_position": 8,
    "max_perturbations_per_seq": 32,
    "restrict_to_think_region": True,
    "think_open_token_id": 151667,
    "think_close_token_id": 151668,
    "seed": None,
    # v2 knobs (per-prompt deterministic + loss-mask). Defaults preserve v1.
    "deterministic": False,
    "mask_from_loss": False,
    "prompt_exploration_prob": 1.0,
}


# v2 side-channel: dropped-token positions keyed by per-request UUID stamped
# from agent_loop. Populated inside ``apply`` when a deterministic explore
# request hits a trigger; consumed once by vllm_async_server at request
# completion via :func:`consume_dropped_positions`. Lives at module scope so
# it survives across BatchUpdate moves and is process-wide accessible.
_DROPPED_POSITIONS_LOCK = threading.Lock()
_DROPPED_POSITIONS: dict[str, list[int]] = {}


def consume_dropped_positions(req_uuid: str) -> list[int]:
    """Pop and return the list of dropped token positions for ``req_uuid``.

    Called once by ``vllm_async_server`` when finalizing an exploration
    request. If the LP never recorded any drops for this UUID (e.g. the
    request had no trigger), returns an empty list. Idempotent: a second
    call returns ``[]``.
    """
    if not req_uuid:
        return []
    with _DROPPED_POSITIONS_LOCK:
        return _DROPPED_POSITIONS.pop(req_uuid, [])


# One-shot debug-print flags. Print key state once per worker process so we
# can confirm in logs that the LP is wired in and firing as expected.
_RVRL_DEBUG_INIT_PRINTED = False
_RVRL_DEBUG_FIRST_UPDATE_PRINTED = False
_RVRL_DEBUG_FIRST_ACTIVE_PRINTED = False
_RVRL_DEBUG_FIRST_PERTURB_PRINTED = False


# Module-level counters aggregated across all LP instances in this process.
# Reset by :func:`flush_lp_counters`. Updated under :data:`_LP_COUNTERS_LOCK`.
_LP_COUNTERS_LOCK = threading.Lock()
_LP_COUNTERS: dict = {
    # positions where active explore seq was scheduled (gate considered)
    "active_positions": 0,
    # positions skipped because pos < min_position
    "skipped_min_pos": 0,
    # positions skipped because outside <think> region (or top1 is think tag)
    "skipped_outside_think": 0,
    # positions where max_prob > tau (post-region/min_pos gate)
    "triggered": 0,
    # positions actually perturbed (subset of triggered, gated by perturb_prob)
    "perturbed": 0,
    # finished sequences observed (via removed/added events)
    "finished_seqs": 0,
    # sequences that hit the per-seq perturbation cap before finishing
    "cap_hit_seqs": 0,
    # sum of perturbation counts at finish-time across finished seqs
    "perturb_count_sum": 0,
    # rolling sample of "active explore seqs" count per apply() invocation
    "active_seq_count_sum": 0,
    "active_seq_count_steps": 0,
}


def set_exploration_config(cfg: dict) -> None:
    """Override module-level exploration config.

    Called by verl's vLLM launcher before the engine is constructed. The
    logits processor instance reads from this dict in ``__init__``.
    """
    global _EXPLORATION_CFG
    _EXPLORATION_CFG.update(cfg)


def flush_lp_counters() -> dict:
    """Atomically snapshot counters and reset to zero.

    Returns the previous counter values. Safe to call from any thread
    (including a Ray remote method). When the LP never fired, returns
    a dict of zero counters.
    """
    with _LP_COUNTERS_LOCK:
        snap = dict(_LP_COUNTERS)
        for k in _LP_COUNTERS:
            _LP_COUNTERS[k] = 0
    return snap


class EntropyDropoutLP(LogitsProcessor):
    """vLLM v1 logits processor for controlled per-token exploration."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        is_pin_memory: bool,
    ) -> None:
        # vLLM workers are spawned (not forked) when running inside a Ray
        # actor, so the in-memory ``_EXPLORATION_CFG`` set by the launcher
        # in the parent process is reset to defaults here. Recover the
        # config from the env var written by ``vllm_async_server`` before
        # engine init.
        import json as _json
        import os as _os
        _env_cfg = _os.environ.get("VERL_EXPLORATION_CFG")
        if _env_cfg and not _EXPLORATION_CFG["enable"]:
            try:
                set_exploration_config(_json.loads(_env_cfg))
            except Exception:
                pass
        cfg = _EXPLORATION_CFG

        global _RVRL_DEBUG_INIT_PRINTED
        if not _RVRL_DEBUG_INIT_PRINTED:
            _RVRL_DEBUG_INIT_PRINTED = True
            print(
                f"[rvrl-debug] EntropyDropoutLP.__init__ "
                f"pid={_os.getpid()} enable={cfg['enable']} "
                f"trigger_mode={cfg.get('trigger_mode', 'high')} "
                f"tau={cfg['top_prob_threshold']} "
                f"tau_low={cfg.get('tau_low', 0.3)} tau_high={cfg.get('tau_high', 0.7)} "
                f"p={cfg['perturb_prob']} deterministic={cfg.get('deterministic', False)} "
                f"mask_from_loss={cfg.get('mask_from_loss', False)} "
                f"prompt_explore_prob={cfg.get('prompt_exploration_prob', 1.0)} "
                f"drop_top_k={cfg['drop_top_k']} min_pos={cfg['min_position']} "
                f"cap={cfg['max_perturbations_per_seq']} "
                f"restrict_think={cfg['restrict_to_think_region']} "
                f"env_cfg_present={_env_cfg is not None} "
                f"max_reqs={int(vllm_config.scheduler_config.max_num_seqs)}",
                flush=True,
            )

        self.enable: bool = bool(cfg["enable"])
        self.trigger_mode: str = str(cfg.get("trigger_mode", "high"))
        self.tau: float = float(cfg["top_prob_threshold"])
        self.tau_low: float = float(cfg.get("tau_low", 0.3))
        self.tau_high: float = float(cfg.get("tau_high", 0.7))
        self.p: float = float(cfg["perturb_prob"])
        self.drop_top_k: int = int(cfg["drop_top_k"])
        self.min_pos: int = int(cfg["min_position"])
        self.cap: int = int(cfg["max_perturbations_per_seq"])
        self.restrict_think: bool = bool(cfg["restrict_to_think_region"])
        self.think_open: int = int(cfg["think_open_token_id"])
        self.think_close: int = int(cfg["think_close_token_id"])
        # v2: deterministic drop (skip the per-token Bernoulli gate when True).
        self.deterministic: bool = bool(cfg.get("deterministic", False))
        seed = cfg.get("seed")

        self.device = device
        self.max_reqs: int = int(vllm_config.scheduler_config.max_num_seqs)

        self.active = torch.zeros(self.max_reqs, dtype=torch.bool, device=device)
        self.inside_think = torch.zeros(self.max_reqs, dtype=torch.bool, device=device)
        self.perturb_count = torch.zeros(self.max_reqs, dtype=torch.int32, device=device)
        self.pos_count = torch.zeros(self.max_reqs, dtype=torch.int32, device=device)

        self.output_tok_refs: dict[int, list[int]] = {}
        # v2: slot -> per-request UUID (stamped by agent_loop via extra_args).
        # Lets ``apply`` record dropped positions to the module-level table
        # under the stable per-request key rather than the volatile slot idx.
        self.idx_to_req: dict[int, str] = {}

        self.gen = torch.Generator(device=device)
        if seed is not None:
            self.gen.manual_seed(int(seed))

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: Optional[BatchUpdate]) -> None:
        if batch_update is None:
            return

        # On removal of an active explore seq, fold its final perturb_count
        # into module-level counters so we can compute per-seq stats.
        finished_active = 0
        finished_perturb_sum = 0
        finished_cap_hit = 0
        for idx in batch_update.removed:
            if bool(self.active[idx].item()):
                finished_active += 1
                pc = int(self.perturb_count[idx].item())
                finished_perturb_sum += pc
                if pc >= self.cap:
                    finished_cap_hit += 1
            self.active[idx] = False
            self.inside_think[idx] = False
            self.output_tok_refs.pop(idx, None)
            # v2: drop the slot->uuid binding; the dropped-positions list in
            # _DROPPED_POSITIONS stays alive until the consumer pops it.
            self.idx_to_req.pop(idx, None)
        if finished_active:
            try:
                with _LP_COUNTERS_LOCK:
                    _LP_COUNTERS["finished_seqs"] += finished_active
                    _LP_COUNTERS["perturb_count_sum"] += finished_perturb_sum
                    _LP_COUNTERS["cap_hit_seqs"] += finished_cap_hit
            except Exception:
                pass

        global _RVRL_DEBUG_FIRST_UPDATE_PRINTED
        for idx, params, _prompt_ids, output_tok_ids in batch_update.added:
            extra = params.extra_args
            is_explore = bool(
                self.enable
                and extra is not None
                and extra.get("rvrl_exploration", False)
            )

            if not _RVRL_DEBUG_FIRST_UPDATE_PRINTED:
                _RVRL_DEBUG_FIRST_UPDATE_PRINTED = True
                import os as __os
                print(
                    f"[rvrl-debug] update_state.added pid={__os.getpid()} "
                    f"idx={idx} self.enable={self.enable} "
                    f"extra_args_type={type(extra).__name__} "
                    f"extra_args={extra} is_explore={is_explore}",
                    flush=True,
                )

            if is_explore:
                self.active[idx] = True
                self.inside_think[idx] = False
                self.perturb_count[idx] = 0
                self.pos_count[idx] = 0
                self.output_tok_refs[idx] = output_tok_ids
                # v2: bind slot -> per-request UUID for the side-channel table.
                req_uuid = extra.get("rvrl_req_uuid") if extra is not None else None
                if req_uuid:
                    self.idx_to_req[idx] = str(req_uuid)
                else:
                    self.idx_to_req.pop(idx, None)
            else:
                self.active[idx] = False
                self.inside_think[idx] = False
                self.output_tok_refs.pop(idx, None)
                self.idx_to_req.pop(idx, None)

        for a, b, direct in batch_update.moved:
            if direct == MoveDirectionality.SWAP:
                for t in (self.active, self.inside_think, self.perturb_count, self.pos_count):
                    tmp = t[a].clone()
                    t[a] = t[b]
                    t[b] = tmp
                ra = self.output_tok_refs.pop(a, None)
                rb = self.output_tok_refs.pop(b, None)
                if ra is not None:
                    self.output_tok_refs[b] = ra
                if rb is not None:
                    self.output_tok_refs[a] = rb
                # v2: mirror idx_to_req swap
                ua = self.idx_to_req.pop(a, None)
                ub = self.idx_to_req.pop(b, None)
                if ua is not None:
                    self.idx_to_req[b] = ua
                if ub is not None:
                    self.idx_to_req[a] = ub
            else:
                self.active[b] = self.active[a]
                self.inside_think[b] = self.inside_think[a]
                self.perturb_count[b] = self.perturb_count[a]
                self.pos_count[b] = self.pos_count[a]
                self.active[a] = False
                self.inside_think[a] = False
                ra = self.output_tok_refs.pop(a, None)
                if ra is not None:
                    self.output_tok_refs[b] = ra
                else:
                    self.output_tok_refs.pop(b, None)
                # v2: mirror idx_to_req unidirectional move
                ua = self.idx_to_req.pop(a, None)
                if ua is not None:
                    self.idx_to_req[b] = ua
                else:
                    self.idx_to_req.pop(b, None)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        B = logits.size(0)
        active_slice = self.active[:B]
        n_active = int(active_slice.sum().item())
        if n_active == 0:
            return logits

        global _RVRL_DEBUG_FIRST_ACTIVE_PRINTED
        if not _RVRL_DEBUG_FIRST_ACTIVE_PRINTED:
            _RVRL_DEBUG_FIRST_ACTIVE_PRINTED = True
            import os as __os
            print(
                f"[rvrl-debug] apply.first_active pid={__os.getpid()} "
                f"B={B} n_active={n_active} self.enable={self.enable} "
                f"restrict_think={self.restrict_think}",
                flush=True,
            )

        # accumulate active-seq sample (per scheduling step)
        try:
            with _LP_COUNTERS_LOCK:
                _LP_COUNTERS["active_seq_count_sum"] += n_active
                _LP_COUNTERS["active_seq_count_steps"] += 1
                _LP_COUNTERS["active_positions"] += n_active
        except Exception:
            pass

        if self.restrict_think and self.output_tok_refs:
            for idx, toks in self.output_tok_refs.items():
                if idx >= B or not toks:
                    continue
                last = toks[-1]
                if last == self.think_open:
                    self.inside_think[idx] = True
                elif last == self.think_close:
                    self.inside_think[idx] = False

        self.pos_count[:B] = torch.where(
            active_slice,
            self.pos_count[:B] + 1,
            self.pos_count[:B],
        )

        # tally early-skip reasons (positions where active but masked out before LP probe)
        skipped_min_pos = int(
            (active_slice & (self.pos_count[:B] < self.min_pos)).sum().item()
        )
        if self.restrict_think:
            region_ok = self.inside_think[:B]
            skipped_outside_think = int(
                (active_slice & (~region_ok) & (self.pos_count[:B] >= self.min_pos)).sum().item()
            )
        else:
            region_ok = torch.ones_like(active_slice)
            skipped_outside_think = 0
        try:
            with _LP_COUNTERS_LOCK:
                _LP_COUNTERS["skipped_min_pos"] += skipped_min_pos
                _LP_COUNTERS["skipped_outside_think"] += skipped_outside_think
        except Exception:
            pass

        gate = (
            active_slice
            & region_ok
            & (self.pos_count[:B] >= self.min_pos)
            & (self.perturb_count[:B] < self.cap)
        )
        if not gate.any():
            return logits

        probs = torch.softmax(logits, dim=-1)
        top_probs, top_idx = torch.topk(probs, self.drop_top_k, dim=-1)

        top1_prob = top_probs[:, 0]
        if self.trigger_mode == "band":
            # Medium-confidence trigger: catch genuine "decision points" where
            # alternatives are competitive (not the model's high-confidence ruts).
            trigger = (top1_prob > self.tau_low) & (top1_prob < self.tau_high) & gate
        else:  # "high"
            trigger = (top1_prob > self.tau) & gate

        if self.restrict_think:
            top1 = top_idx[:, 0]
            trigger = trigger & (top1 != self.think_open) & (top1 != self.think_close)

        n_trigger = int(trigger.sum().item())
        if n_trigger == 0:
            return logits

        if self.deterministic:
            # v2: skip the per-token Bernoulli gate; every triggered position
            # is dropped. Matches user-requested "drop 100% when active".
            do_perturb = trigger
        else:
            roll = torch.rand(B, generator=self.gen, device=logits.device)
            do_perturb = trigger & (roll < self.p)
        rows = do_perturb.nonzero(as_tuple=True)[0]
        n_perturb = int(rows.numel())

        try:
            with _LP_COUNTERS_LOCK:
                _LP_COUNTERS["triggered"] += n_trigger
                _LP_COUNTERS["perturbed"] += n_perturb
        except Exception:
            pass

        if n_perturb == 0:
            return logits

        global _RVRL_DEBUG_FIRST_PERTURB_PRINTED
        if not _RVRL_DEBUG_FIRST_PERTURB_PRINTED:
            _RVRL_DEBUG_FIRST_PERTURB_PRINTED = True
            import os as __os
            print(
                f"[rvrl-debug] apply.first_perturb pid={__os.getpid()} "
                f"n_active={n_active} n_trigger={n_trigger} n_perturb={n_perturb} "
                f"first_top_prob={float(top_probs[rows[0], 0].item()):.3f} "
                f"first_top_id={int(top_idx[rows[0], 0].item())}",
                flush=True,
            )

        logits[rows.unsqueeze(1), top_idx[rows, : self.drop_top_k]] = float("-inf")
        self.perturb_count[rows] += 1

        # v2: record dropped-token positions for downstream loss masking.
        # The position recorded is the 1-indexed response position (matches
        # pos_count at this point in apply()). We store under the
        # per-request UUID so the consumer can pop it after the request
        # finalizes. Only paid when idx_to_req is non-empty (i.e. agent_loop
        # stamped UUIDs for explore requests).
        if self.idx_to_req:
            rows_cpu = rows.detach().to("cpu").tolist()
            pos_at_drop = self.pos_count[rows].detach().to("cpu").tolist()
            with _DROPPED_POSITIONS_LOCK:
                for r, p in zip(rows_cpu, pos_at_drop):
                    uuid = self.idx_to_req.get(int(r))
                    if uuid:
                        _DROPPED_POSITIONS.setdefault(uuid, []).append(int(p) - 1)
        return logits

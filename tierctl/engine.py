"""The replay engine: one deterministic timeline for reads, writes and moves.

Model in one paragraph.  Every object lives on exactly one tier; while a
migration runs it has a second, *unpublished* copy on the destination.  Reads
are served by the published copy, so a reader never waits for a migration to
become visible.  A migration is background work with a finish time; at finish
the destination copy is published atomically and the source copy becomes
stale.  The stale copy is detached at publish, or as soon as the last reader
that opened it before publish is done -- never later than its I/O completion.

Readers do pay for migrations in a different currency: bandwidth.  Each active
transfer on a tier raises the service time of foreground reads on that tier
(``contention_per_transfer``).  Reads also queue behind each other per tier, so
``wait`` includes both queueing and transfer.  Migrations themselves run at
the raw rate when it is alone.  Foreground readers pay for concurrency
through ``contention_per_transfer``; a copy's own duration does not embed a
second, independent throttle.

Destination pressure.  A promotion reserves its destination bytes *before* the
copy starts, so it can never fail halfway for lack of space.  Consequently the
capacity story is decided earlier: a promotion is admitted only while the
fast tier will still have ``reserve_bytes`` free afterwards, and when it is
too full the engine demotes cold objects first.  A promotion that cannot start is counted as deferred and retried when
the next demotion completes.  An object that becomes hot *while being
demoted* is rescued: the demotion is aborted, the unpublished slow copy is
dropped, and the object stays on the fast tier.  That is the middle-of-flight
case the design is about.
"""

from __future__ import annotations

import heapq
import math
from typing import Optional

from . import heat
from .config import Policy
from .metrics import (
    ROLE_DST_PUBLISHED,
    ROLE_SRC_COPYING,
    ROLE_STALE_SRC,
    ROLE_STEADY,
    Metrics,
    ReadRecord,
)
from .tiers import CapacityError, Ledger, Migration, ObjectState, make_tiers
from .trace import Op, Trace


class EngineError(RuntimeError):
    """A replay invariant was violated.  Never expected in normal operation."""


class Engine:
    def __init__(self, policy: Optional[Policy] = None, *, trace_name: str = "trace"):
        self.policy = policy or Policy()
        self.tiers = make_tiers(self.policy)
        self.ledger = Ledger(self.tiers)
        self.metrics = Metrics()
        self.trace_name = trace_name
        self.now = 0.0
        # Promotion queue, ordered by enqueue time (ties by sequence number).
        # ``_queued_ids`` mirrors it so membership is O(1).
        self._queue: list[tuple[float, int, str]] = []
        self._queued_ids: set[str] = set()
        self._queue_seq = 0
        self._active: list[Migration] = []
        self._active_by_id: dict[str, Migration] = {}
        self._pending_release: list[Migration] = []
        self._deferred: set[str] = set()
        self._false_hot: set[str] = set()
        self._declared_hot: set[str] = set()
        self._oversized: set[str] = set()
        self._dirty: set[str] = set()
        # Demotion readiness is two lazy heaps instead of a scan of the fast
        # tier on every operation:
        #   _demote_heap  (ready_at, gen, oid) -- the instant an untouched
        #                 object's heat *and* idle clocks would both let go;
        #   _victim_heap  (rank, last_access, oid, gen) -- ready objects,
        #                 coldest first.
        # A touch bumps ``_demote_gen[obj_id]``, so entries pushed with an old
        # generation are skipped on pop in O(1) rather than searched for.
        self._demote_heap: list[tuple[float, int, str]] = []
        self._victim_heap: list[tuple[float, float, str, int]] = []
        self._demote_gen: dict[str, int] = {}
        self._demote_dirty: set[str] = set()
        self._gen_counter = 0
        self._closed = False
        self.rescued = 0
    # ==================================================================
    # Public replay API
    # ==================================================================
    def replay(self, trace: Trace) -> Metrics:
        for op in trace:
            self._step(op)
        # Past the last trace event the world stops generating work.  We still
        # let copies already in flight finish, because a real manager would,
        # but we must not invent new demotions: those would be triggered by
        # simulated idle time nobody asked about, and would show up in the
        # byte ledger as if the workload had caused them.
        self._closed = True
        self._drain()
        self._sample()
        return self.metrics

    def _step(self, op: Op) -> None:
        self._advance_to(op.t)
        if op.kind == "create":
            self._create(op.path, op.size or 0)
        elif op.kind == "read":
            self._read(op.path, op.nbytes)
        elif op.kind == "write":
            self._write(op.path, op.nbytes)
        elif op.kind == "stat":
            self._require(op.path)
            obj = self.ledger.objects[op.path]
            heat.metadata_visit(self.policy, obj, self.now)
            self._mark_dirty(obj)
        elif op.kind == "list":
            self._list(op.path)
        elif op.kind == "delete":
            self._delete(self._require(op.path))
        else:  # pragma: no cover - parse guard
            raise EngineError(f"unhandled op {op.kind!r}")
        self._maybe_schedule()

    # ==================================================================
    # Filesystem operations
    # ==================================================================
    def _require(self, path: str) -> ObjectState:
        try:
            return self.ledger.objects[path]
        except KeyError:
            raise EngineError(f"{path!r} referenced but never created") from None

    def _create(self, path: str, size: int) -> None:
        existing = self.ledger.objects.get(path)
        if existing is not None:
            self._delete(existing)
        obj = ObjectState(
            id=path,
            size=size,
            origin="t1",
            kind="small" if size <= self.policy.small_size else "large",
            first_seen=self.now,
        )
        self.ledger.add(obj)
        self.ledger.attach(obj, "t1")
        self._invalidate_demote(obj.id)
        self._mark_dirty(obj)
        self.metrics.event(self.now, "create", path, f"{size} B -> t1")

    def _delete(self, obj: ObjectState) -> None:
        mig = self._migration_for(obj.id)
        if mig is not None:
            self._abort(mig, "object-deleted")
        if obj.id in self._queued_ids:
            self._queued_ids.discard(obj.id)
            self._queue = [e for e in self._queue if e[2] != obj.id]
            heapq.heapify(self._queue)
        self._pending_release = [m for m in self._pending_release if m.obj_id != obj.id]
        self.ledger.remove(obj)
        self._invalidate_demote(obj.id)
        self._demote_gen.pop(obj.id, None)
        self._deferred.discard(obj.id)
        self.metrics.event(self.now, "delete", obj.id, "removed from all tiers")

    def _list(self, directory: str) -> None:
        prefix = directory + "/" if directory else ""
        for obj in self.ledger.objects.values():
            if obj.id.startswith(prefix) or (not prefix and "/" not in obj.id):
                heat.metadata_visit(self.policy, obj, self.now)
                self._mark_dirty(obj)

    def _read(self, path: str, nbytes: int) -> None:
        obj = self._require(path)
        tier_name = obj.serving_tier()
        if tier_name is None:  # pragma: no cover - every object has a copy
            raise EngineError(f"{path!r} has no serving copy")
        nbytes = min(nbytes, obj.size)
        tier = self.tiers[tier_name]

        mig = self._migration_for(obj.id)
        role = self._classify(mig, tier_name)

        # Bandwidth contention: every transfer touching this tier costs
        # foreground readers a slice of the tier.
        transfers = 0
        for m in self._active:
            if m.released is None and (m.src == tier_name or m.dst == tier_name):
                transfers += 1
        effective_bps = tier.read_bps / (1.0 + self.policy.contention_per_transfer * transfers)
        service = (nbytes / effective_bps + tier.latency) * self.policy.service_factor

        queue = max(0.0, tier.busy_until - self.now)
        wait = queue + service
        finish = self.now + wait
        tier.busy_until = max(tier.busy_until, self.now) + service

        # A read that opened the source before publish and is still running at
        # publish keeps the stale copy alive until it finishes.
        spanned = (
            mig is not None
            and mig.published is None
            and tier_name == mig.src
            and finish > mig.finish
        )
        if spanned:
            mig.hold_until = max(mig.hold_until, finish)
            role = ROLE_STALE_SRC

        obj.note_read(nbytes, cache_hit=(tier_name == "t0"), now=self.now)
        heat.byte_access(self.policy, obj, nbytes, self.now)
        self._mark_dirty(obj)
        self.metrics.record_read(
            ReadRecord(
                t=self.now,
                obj=path,
                size=nbytes,
                tier=tier_name,
                wait=wait,
                role=role,
                migration=mig,
                spanned_publish=spanned,
                published_at_read=mig.published if mig is not None else None,
                copies_at_read=tuple(sorted(obj.copies)),
            )
        )

        # The read may have made a demotion victim hot again.
        if mig is not None and mig.direction == "demote" and mig.published is None:
            if heat.worth_keeping(self.policy, obj, self.now):
                self._abort(mig, "rescued-heated-mid-demote")
                self.rescued += 1
                self.metrics.event(self.now, "rescue", path, "kept on t0, demotion aborted")
                self._maybe_schedule()

    def _classify(self, mig: Optional[Migration], tier_name: str) -> str:
        if mig is None:
            return ROLE_STEADY
        if mig.published is None:
            return ROLE_SRC_COPYING if tier_name == mig.src else ROLE_STEADY
        if tier_name == mig.dst:
            return ROLE_DST_PUBLISHED
        if tier_name == mig.src:
            return ROLE_STALE_SRC
        return ROLE_STEADY

    def _write(self, path: str, nbytes: int) -> None:
        obj = self._require(path)
        nbytes = min(nbytes, obj.size)
        tier_name = obj.serving_tier() or "t1"
        tier = self.tiers[tier_name]
        service = (nbytes / tier.write_bps + tier.latency) * self.policy.service_factor
        wait = max(0.0, tier.busy_until - self.now) + service
        tier.busy_until = max(tier.busy_until, self.now) + service
        obj.note_write(nbytes, now=self.now)
        obj.visits += 1
        heat.byte_access(self.policy, obj, nbytes, self.now + wait)
        self._mark_dirty(obj)
        self.metrics.record_write(tier_name, nbytes)
        self.metrics.event(self.now, "write", path, f"{nbytes} B -> {tier_name}")

    # ==================================================================
    # Timeline
    # ==================================================================
    def _next_action_time(self) -> Optional[float]:
        """Only *strictly future* instants.  A cold time equal to now is acted
        on immediately by the scheduler instead of being scheduled again, which
        would otherwise spin the timeline.  Queue entries are never future:
        they were enqueued at or before ``now``."""
        times = [m.finish for m in self._active if m.active and m.published is None]
        times.extend(m.release_at for m in self._pending_release if m.release_at is not None)
        if not self._closed:
            cold = self._next_cold_time()
            if cold is not None and cold > self.now + 1e-12:
                times.append(cold)
        future = [x for x in times if x > self.now + 1e-12]
        return min(future) if future else None

    def _advance_to(self, t: float) -> None:
        guard = 0
        while True:
            nxt = self._next_action_time()
            if nxt is None or nxt > t:
                break
            self.now = max(self.now, nxt)
            self._fire()
            guard += 1
            if guard > 200_000:  # pragma: no cover
                raise EngineError("timeline did not advance")
        self.now = max(self.now, t)

    def _fire(self) -> None:
        # 0. Background pass: the tiering daemon wakes when an object has
        #    actually become cold and idle, not on a fixed poll.  Once the
        #    trace is over, only started copies are allowed to finish.
        if not self._closed:
            self._schedule_demotions()
        # 1. Publish completed copies.
        for mig in [m for m in self._active if m.active and m.published is None and m.finish <= self.now]:
            self._publish(mig)
        # 2. Release stale copies whose readers are done.
        for mig in list(self._pending_release):
            if mig.release_at is not None and mig.release_at <= self.now:
                self._finish_release(mig)
        # 3. Start queued work, after releases so freed space is visible.
        #    Anything that was blocked on space deserves another look now.
        if not self._closed:
            self._dirty |= self._deferred
            self._start_queued()
        self._sample()

    def _drain(self) -> None:
        guard = 0
        while True:
            nxt = self._next_action_time()
            if nxt is None:
                break
            self.now = max(self.now, nxt)
            self._fire()
            guard += 1
            if guard > 200_000:  # pragma: no cover
                raise EngineError("timeline did not drain")

    def _sample(self) -> None:
        self.metrics.sample(
            self.now, self.tiers["t0"].used, self.ledger.dual_bytes(), self.ledger.dual_count()
        )

    # ==================================================================
    # Scheduling
    # ==================================================================
    def _maybe_schedule(self) -> None:
        # Re-examine only objects whose heat or counters changed since the last
        # decision.  Touching every object on every op is O(ops x objects) and
        # dominates runtime on traces with thousands of files; heat decays
        # monotonically between touches, so an object that was not hot last
        # time cannot have become hotter without a new access to it.
        self._schedule_promotions()
        self._schedule_demotions()
        self._start_queued()

    def _candidates(self) -> list[ObjectState]:
        out = []
        for obj in self._dirty_objects():
            if obj.pinned or obj.on_fast:
                continue
            if self._migration_for(obj.id) is not None:
                continue
            ok, reason = heat.promotion_verdict(self.policy, obj, self.now)
            if heat.effective_heat(self.policy, obj, self.now) >= self.policy.promote_hot:
                if obj.id not in self._declared_hot:
                    self._declared_hot.add(obj.id)
                    self.metrics.heat_declared_hot += 1
            if ok:
                out.append(obj)
            elif reason == "no-payback" and obj.id not in self._false_hot:
                # Heat said yes, arithmetic said no.  This is the cost of a
                # size-blind rule, and it is reported rather than hidden.
                self._false_hot.add(obj.id)
                self.metrics.heat_false_positives += 1
                self.metrics.event(self.now, "false-hot", obj.id, "hot by rule, will not repay the copy")
        out.sort(key=lambda o: heat.priority(self.policy, o, self.now), reverse=True)
        return out

    def _dirty_objects(self) -> list[ObjectState]:
        """Objects whose state changed since the last scheduling pass.

        Promotion decisions depend on accumulated heat and observed reads,
        both of which only move when the object is touched.  Decay makes heat
        fall, never rise, so an untouched object that failed the gate cannot
        start passing it.  ``_mark_dirty`` is called for every access.
        """
        objs = [self.ledger.objects[oid] for oid in self._dirty if oid in self.ledger.objects]
        self._dirty.clear()
        return objs

    def _mark_dirty(self, obj: ObjectState) -> None:
        self._dirty.add(obj.id)
        self._invalidate_demote(obj.id)

    def _schedule_promotions(self) -> None:
        limit = self.policy.tier0_capacity - self.policy.effective_reserve
        for obj in self._candidates():
            if obj.id in self._queued_ids or obj.id in self._active_by_id:
                self._deferred.discard(obj.id)
                continue
            if obj.size > self.policy.tier0_capacity - self.policy.effective_reserve:
                # Can never fit, whatever else is on the tier.  Count once and
                # stop considering it, instead of deferring forever.
                if obj.id not in self._oversized:
                    self._oversized.add(obj.id)
                    self.metrics.too_large += 1
                    self.metrics.event(
                        self.now, "too-large", obj.id,
                        f"{obj.size} B cannot fit on the fast tier",
                    )
                continue
            if len(self._active) >= self.policy.max_parallel:
                self._mark_deferred(obj, "all migration slots busy")
                continue
            if self.tiers["t0"].used + obj.size > limit:
                self._mark_deferred(obj, "no room above reserve")
                continue
            self._deferred.discard(obj.id)
            self._queue_seq += 1
            heapq.heappush(self._queue, (self.now, self._queue_seq, obj.id))
            self._queued_ids.add(obj.id)
            self.metrics.event(self.now, "queue-promote", obj.id, f"{obj.size} B")

    # ------------------------------------------------------------------
    # Demotion index: who may be demoted, and when.  Maintained lazily.
    # ------------------------------------------------------------------
    def _demote_rank(self, obj: ObjectState) -> float:
        """Coldest-first ordering for victims, independent of ``now``.

        Heat decays exponentially at the same rate for every object, so the
        *current* heat ordering equals the ordering of ``ln(hot) +
        heat_t * ln(rate)`` -- computed in log space so a long idle period
        cannot underflow to a division by zero.  An object that was never
        accessed has heat 0 and ranks coldest (``-inf``).
        """
        if obj.hot <= 0.0:
            return -math.inf
        return math.log(obj.hot) + obj.heat_t * math.log(self.policy.aging_per_sec)

    def _invalidate_demote(self, obj_id: str) -> None:
        """Cheap: bump the object's generation.  Heap entries carry the
        generation they were pushed with, so old entries are skipped on pop
        instead of being searched for and deleted."""
        self._gen_counter += 1
        self._demote_gen[obj_id] = self._gen_counter
        self._demote_dirty.add(obj_id)

    def _demote_eligible(self, obj: ObjectState) -> bool:
        return not obj.pinned and obj.on_fast and "t1" not in obj.copies

    def _refresh_demote_index(self) -> None:
        """Give every touched object exactly one live index entry.

        An object that is ready now goes to the victim heap, ordered
        coldest-first; one that is not yet ready goes to the readiness heap
        with the instant it will be.  A later touch bumps its generation, so
        the old entry is skipped on pop rather than searched for.
        """
        for obj_id in self._demote_dirty:
            obj = self.ledger.objects.get(obj_id)
            if obj is None or not self._demote_eligible(obj):
                continue
            gen = self._demote_gen.get(obj_id, 0)
            threshold = self.policy.promote_hot * self.policy.demote_factor
            idle_at = max(obj.last_access, obj.first_seen) + self.policy.idle_demote_sec
            if obj.hot <= threshold or self.policy.aging_per_sec >= 1.0:
                ready_at = idle_at
            else:
                # Aim just *below* the threshold: demotion triggers on
                # strictly less than the keep floor, so landing exactly on it
                # would wake the daemon for no reason.
                cold_at = obj.heat_t + math.log(threshold * 0.98 / obj.hot) / math.log(self.policy.aging_per_sec)
                ready_at = max(cold_at, idle_at)
            if ready_at <= self.now:
                heapq.heappush(self._victim_heap, (self._demote_rank(obj), obj.last_access, obj_id, gen))
            else:
                heapq.heappush(self._demote_heap, (ready_at, gen, obj_id))
        self._demote_dirty.clear()

    def _collapse_cold_heap(self) -> None:
        """Move readiness-heap entries that fired and are still current into
        the victim heap.

        A stale generation means the object was touched at or after its ready
        time, so its new entry (if any) is already in one of the heaps and
        this one must be ignored.
        """
        heap = self._demote_heap
        while heap:
            ready_at, gen, obj_id = heap[0]
            obj = self.ledger.objects.get(obj_id)
            if gen != self._demote_gen.get(obj_id, -1) or obj is None or not self._demote_eligible(obj):
                heapq.heappop(heap)
                continue
            if ready_at > self.now + 1e-12:
                break
            heapq.heappop(heap)
            heapq.heappush(self._victim_heap, (self._demote_rank(obj), obj.last_access, obj_id, gen))

    def _next_cold_time(self) -> Optional[float]:
        """When may the first fast-tier object become demotable?

        Heat decays exponentially, so "cold enough" is a closed-form time, and
        "idle long enough" is another; the readiness heap holds the later of
        the two per object, so the daemon wakes at the moment something
        actually crosses instead of polling.  Nothing is scanned here -- only
        entries that popped at or before ``now`` are re-evaluated.
        """
        if self._closed:
            return None
        if len(self._active) >= self.policy.max_parallel:
            return None
        if self.tiers["t0"].used <= self.policy.tier0_capacity * self.policy.demote_watermark:
            return None
        # Index whatever was touched since the last query.  This is the set of
        # objects the current op or timer wake-up actually changed, so it is
        # O(touched) rather than O(tier occupants).
        self._refresh_demote_index()
        self._collapse_cold_heap()
        return self._demote_heap[0][0] if self._demote_heap else None

    def _mark_deferred(self, obj: ObjectState, why: str) -> None:
        # Count each object once per contiguous blocked stretch, not once per
        # decision point -- otherwise this number just tracks trace length.
        if obj.id not in self._deferred:
            self._deferred.add(obj.id)
            self.metrics.deferred += 1
            self.metrics.event(self.now, "defer", obj.id, why)

    def _schedule_demotions(self, *, force: bool = False) -> None:
        t0 = self.tiers["t0"]
        high = self.policy.tier0_capacity * self.policy.demote_watermark
        # Normally demotion only starts once the tier is above the water mark.
        # ``force`` is used when a queued promotion is blocked by space but
        # the tier has not crossed the mark yet: the space is needed now.
        if not force and t0.used <= high:
            return
        if len(self._active) >= self.policy.max_parallel:
            return
        self._refresh_demote_index()
        self._collapse_cold_heap()
        # Pop the coldest ready objects.  Each entry is checked against live
        # state: it may have been superseded by a touch (generation), moved
        # into a promotion, or become ineligible.
        heap = self._victim_heap
        while heap:
            if len(self._active) >= self.policy.max_parallel:
                break
            if not force and t0.used <= high:
                break
            _, _, obj_id, gen = heap[0]
            oid_ok = gen == self._demote_gen.get(obj_id, -1)
            obj = self.ledger.objects.get(obj_id)
            if not oid_ok or obj is None or not self._demote_eligible(obj):
                heapq.heappop(heap)
                continue
            if obj_id in self._queued_ids or obj_id in self._active_by_id:
                heapq.heappop(heap)
                continue
            if self.now - max(obj.last_access, obj.first_seen) < self.policy.idle_demote_sec:
                heapq.heappop(heap)
                # Not idle yet; its readiness time was stale.  Re-index.
                self._demote_dirty.add(obj_id)
                continue
            heapq.heappop(heap)
            if not heat.worth_keeping(self.policy, obj, self.now):
                self._start_demotion(obj, "cold")
            else:
                # Heated since the entry was pushed; re-index from scratch.
                self._demote_dirty.add(obj_id)

    def _start_demotion(self, obj: ObjectState, reason: str) -> None:
        self._start_migration(obj, "t0", "t1", reason)

    def _start_queued(self) -> None:
        if not self._queue:
            return
        limit = self.policy.tier0_capacity - self.policy.effective_reserve
        started_any = False
        while self._queue and len(self._active) < self.policy.max_parallel:
            _, _, obj_id = self._queue[0]
            pend = self.ledger.objects.get(obj_id)
            if pend is None or pend.on_fast or not heat.worth_promoting(self.policy, pend, self.now):
                heapq.heappop(self._queue)
                self._queued_ids.discard(obj_id)
                continue
            if self.tiers["t0"].used + pend.size > limit:
                # Blocked by space, not by slots.  Ask for a demotion now
                # rather than waiting for the next unrelated operation.
                before = self.tiers["t0"].used
                self._schedule_demotions(force=True)
                if self.tiers["t0"].used >= before or not self._active:
                    break  # nothing is happening that could free room
                continue
            heapq.heappop(self._queue)
            self._queued_ids.discard(obj_id)
            self._start_migration(pend, "t1", "t0", "hot")
            started_any = True
        if started_any:
            self._sample()

    def _start_migration(self, obj: ObjectState, src: str, dst: str, reason: str) -> None:
        dst_tier = self.tiers[dst]
        src_tier = self.tiers[src]
        try:
            self.ledger.attach(obj, dst, published=False)
        except CapacityError:
            self.metrics.deferred += 1
            self.metrics.event(self.now, "defer", obj.id, f"does not fit on {dst}")
            return
        # A transfer competes with other transfers for the same tier but runs
        # at the raw rate when it is alone.  Readers are slowed by the
        # contention term instead, so a copy's duration does not embed a
        # second, independent throttle.
        concurrent_src = 1 + sum(
            1 for m in self._active if m.src == src and m.released is None
        )
        concurrent_dst = 1 + sum(
            1 for m in self._active if m.dst == dst and m.released is None
        )
        cost = (
            obj.size * concurrent_src / src_tier.read_bps
            + obj.size * concurrent_dst / dst_tier.write_bps
        )
        mig = Migration(
            obj_id=obj.id,
            src=src,
            dst=dst,
            size=obj.size,
            reason=reason,
            started=self.now,
            finish=self.now + cost,
        )
        self._active.append(mig)
        self._active_by_id[obj.id] = mig
        self.metrics.event(self.now, "start", obj.id, f"{src}->{dst} {obj.size} B, {reason}")
        self._sample()

    # ==================================================================
    # Migration lifecycle
    # ==================================================================
    def _publish(self, mig: Migration) -> None:
        obj = self.ledger.objects.get(mig.obj_id)
        mig.published = self.now
        mig.bytes_copied = mig.size
        if obj is None:  # pragma: no cover - delete aborts first
            mig.active = False
            self._finish_release(mig)
            return
        dst_copy = obj.copy_on(mig.dst)
        if dst_copy is not None:
            dst_copy.published = True
        src_copy = obj.copy_on(mig.src)
        if src_copy is not None:
            src_copy.stale = True
        mig.active = False
        obj.last_migrated = self.now
        self._invalidate_demote(obj.id)
        self.metrics.event(self.now, "publish", obj.id, f"{mig.src}->{mig.dst}")
        if src_copy is None:
            mig.released = self.now
            self._retire(mig)
            self.metrics.record_migration(mig)
            return
        if mig.release_at <= self.now:
            self._detach_source(mig)
            mig.released = self.now
            self._retire(mig)
            self.metrics.record_migration(mig)
        else:
            self.metrics.event(
                self.now, "hold-stale", obj.id, f"{mig.src} held until {mig.release_at:.3f}s by an open reader"
            )
            self._pending_release.append(mig)
        self._sample()

    def _finish_release(self, mig: Migration) -> None:
        self._detach_source(mig)
        mig.released = self.now
        self._pending_release = [m for m in self._pending_release if m is not mig]
        self._retire(mig)
        self.metrics.record_migration(mig)
        self._sample()

    def _detach_source(self, mig: Migration) -> None:
        obj = self.ledger.objects.get(mig.obj_id)
        if obj is None:
            return
        self.ledger.detach(obj, mig.src)
        self.metrics.event(self.now, "release", obj.id, f"dropped stale {mig.src} copy")

    def _abort(self, mig: Migration, reason: str) -> None:
        obj = self.ledger.objects.get(mig.obj_id)
        elapsed = max(0.0, self.now - mig.started)
        mig.aborted = True
        mig.abort_reason = reason
        mig.active = False
        mig.bytes_copied = int(mig.size * min(1.0, elapsed / mig.duration)) if mig.duration > 0 else 0
        if obj is not None:
            self.ledger.detach(obj, mig.dst)
            self.metrics.event(self.now, "abort", obj.id, reason)
        self._retire(mig)
        self._pending_release = [m for m in self._pending_release if m is not mig]
        self.metrics.record_migration(mig)
        self._sample()

    def _retire(self, mig: Migration) -> None:
        """Remove a finished migration from the in-flight index."""
        self._active = [m for m in self._active if m is not mig]
        self._active_by_id.pop(mig.obj_id, None)

    def _migration_for(self, obj_id: str) -> Optional[Migration]:
        return self._active_by_id.get(obj_id)

    # ==================================================================
    # Inspection helpers
    # ==================================================================
    def state(self, path: str) -> Optional[ObjectState]:
        return self.ledger.objects.get(path)

    def active_migrations(self) -> list[Migration]:
        return list(self._active)

    def explain(self, path: str) -> str:
        obj = self.state(path)
        if obj is None:
            return f"{path}: not tracked"
        head = (
            f"{path}: {obj.size} B, kind={obj.kind}, "
            f"heat {heat.effective_heat(self.policy, obj, self.now):.3f}, "
            f"visits {obj.visits} (of which {obj.meta_visits} metadata), "
            f"reads {obj.reads} / {obj.bytes_read} B, writes {obj.writes}, copies {obj.where()}"
        )
        entries = [f"  {e.t:9.3f}s {e.kind:14s} {e.detail}" for e in self.metrics.events if e.obj == path]
        return "\n".join([head, *entries])

    def force_promote(self, path: str) -> None:
        """Operator override: move this object to the fast tier now, ignoring
        heat and the pay-back gate.  Still respects capacity: if there is no
        room the call is a no-op that records why."""
        obj = self._require(path)
        if obj.on_fast:
            return
        limit = self.policy.tier0_capacity - self.policy.effective_reserve
        if self.tiers["t0"].used + obj.size > limit:
            # Forced means "try harder": make room by demoting below the
            # water mark, then admit if there is space.
            self._schedule_demotions(force=True)
        if self.tiers["t0"].used + obj.size > limit or len(self._active) >= self.policy.max_parallel:
            self._mark_deferred(obj, "forced promotion has no room yet")
            return
        self._deferred.discard(obj.id)
        self._start_migration(obj, "t1", "t0", "forced")

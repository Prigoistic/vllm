from collections.abc import Iterable


class ShortLoadGuard:
    """Sends short CPU->GPU loads around the regular load queue and caps the
    regular queue's in-flight copy descriptors until their requests have run.

    A step's GPU work waits for the copy batches in flight when it is issued,
    so the cap holds while any short load is copying and for `hold_steps`
    engine steps after the last one finishes. A cap of 0 pauses regular
    submissions.

    A load is short if it has at most `max_chunks` chunks, or at most
    1/`size_ratio` of the chunks of the regular loads not yet finished.
    """

    def __init__(
        self,
        max_chunks: int,
        guarded_inflight: int,
        hold_steps: int,
        size_ratio: int,
    ):
        self.max_chunks = max_chunks
        self.guarded_inflight = guarded_inflight
        self.hold_steps = hold_steps
        self.size_ratio = size_ratio
        self._jobs: set[int] = set()
        self._bulk: dict[int, int] = {}
        self._step = 0
        self._hold_through_step = -1

    def _active(self) -> bool:
        return bool(self._jobs) or self._step <= self._hold_through_step

    @property
    def inflight_cap(self) -> int | None:
        return self.guarded_inflight if self._active() else None

    def admit(self, job_id: int, num_chunks: int, expedited: bool) -> bool:
        if expedited or num_chunks <= 0:
            return False
        bulk = sum(self._bulk.values())
        if num_chunks > self.max_chunks and not (
            self.size_ratio > 0 and num_chunks * self.size_ratio <= bulk
        ):
            self._bulk[job_id] = num_chunks
            return False
        self._jobs.add(job_id)
        return True

    def release(self, job_id: int) -> None:
        self._jobs.discard(job_id)
        self._bulk.pop(job_id, None)

    def finish(self, job_ids: Iterable[int]) -> None:
        job_ids = set(job_ids)
        for job_id in job_ids:
            self._bulk.pop(job_id, None)
        finished = self._jobs & job_ids
        if finished:
            self._jobs -= finished
            self._hold_through_step = self._step + self.hold_steps

    def begin_step(self) -> None:
        self._step += 1

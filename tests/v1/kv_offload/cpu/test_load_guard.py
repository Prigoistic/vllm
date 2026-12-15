import pytest

from vllm.v1.kv_offload.cpu.load_guard import ShortLoadGuard


def guard(max_chunks=192, guarded_inflight=0, hold_steps=1, size_ratio=0):
    return ShortLoadGuard(max_chunks, guarded_inflight, hold_steps, size_ratio)


def admit(g, job_id, num_chunks, expedited=False):
    return g.admit(job_id, num_chunks, expedited)


def test_short_load_is_guarded():
    g = guard(guarded_inflight=2048)
    assert admit(g, 1, 188)
    assert g.inflight_cap == 2048


@pytest.mark.parametrize(
    "num_chunks, expedited",
    [(193, False), (0, False), (10, True)],
    ids=["too many chunks", "empty load", "already expedited"],
)
def test_loads_that_do_not_qualify_are_not_guarded(num_chunks, expedited):
    g = guard()
    assert not admit(g, 1, num_chunks, expedited)
    assert g.inflight_cap is None


def test_zero_max_chunks_disables_the_guard():
    g = guard(max_chunks=0)
    assert not admit(g, 1, 1, expedited=False)
    assert g.inflight_cap is None


def test_release_undoes_a_rejected_submission():
    g = guard()
    admit(g, 7, 10, expedited=False)
    g.release(7)
    assert g.inflight_cap is None


def test_cap_holds_through_the_next_step_after_the_load_finishes():
    g = guard(hold_steps=1)
    g.begin_step()
    admit(g, 7, 10, expedited=False)
    g.begin_step()
    g.finish([7])
    assert g.inflight_cap == 0
    g.begin_step()
    assert g.inflight_cap == 0
    g.begin_step()
    assert g.inflight_cap is None


def test_polls_between_steps_do_not_use_up_the_hold():
    g = guard(hold_steps=1)
    admit(g, 7, 10, expedited=False)
    g.finish([7])
    for _ in range(5):
        g.finish([])
    g.begin_step()
    assert g.inflight_cap == 0


def test_zero_hold_lifts_at_the_next_step():
    g = guard(hold_steps=0)
    admit(g, 7, 10, expedited=False)
    g.finish([7])
    assert g.inflight_cap == 0
    g.begin_step()
    assert g.inflight_cap is None


def test_cap_holds_until_every_guarded_load_finishes():
    g = guard(hold_steps=0)
    admit(g, 7, 10, expedited=False)
    admit(g, 8, 10, expedited=False)
    g.finish([7])
    g.begin_step()
    assert g.inflight_cap == 0
    g.finish([8])
    g.begin_step()
    assert g.inflight_cap is None


def test_unrelated_completions_do_not_start_the_hold():
    g = guard(hold_steps=0)
    g.finish([3])
    assert g.inflight_cap is None


def test_later_finish_extends_the_hold():
    g = guard(hold_steps=1)
    admit(g, 7, 10, expedited=False)
    admit(g, 8, 10, expedited=False)
    g.finish([7])
    g.begin_step()
    g.finish([8])
    g.begin_step()
    assert g.inflight_cap == 0
    g.begin_step()
    assert g.inflight_cap is None


def test_load_much_smaller_than_queued_bulk_is_guarded():
    g = guard(size_ratio=4)
    assert not admit(g, 1, 1500)
    assert admit(g, 2, 375)
    assert g.inflight_cap == 0


def test_load_near_the_size_of_queued_bulk_is_not_guarded():
    g = guard(size_ratio=4)
    admit(g, 1, 1500)
    assert not admit(g, 2, 376)
    assert g.inflight_cap is None


def test_finished_bulk_no_longer_counts():
    g = guard(size_ratio=4)
    admit(g, 1, 1500)
    g.finish([1])
    assert not admit(g, 2, 375)


def test_released_bulk_no_longer_counts():
    g = guard(size_ratio=4)
    admit(g, 1, 1500)
    g.release(1)
    assert not admit(g, 2, 375)


def test_guarded_loads_do_not_count_as_bulk():
    g = guard(size_ratio=4)
    admit(g, 1, 100)
    assert not admit(g, 2, 25 + 300)


def test_zero_ratio_and_zero_max_chunks_disable_the_guard():
    g = guard(max_chunks=0, size_ratio=0)
    admit(g, 1, 1500)
    assert not admit(g, 2, 1)
    assert g.inflight_cap is None

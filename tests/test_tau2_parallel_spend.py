"""The shared spend ceiling under parallel tau2 workers.

Intent source: the follow-up that with --workers above 1 the runner reserves each call's bound before it starts, so the
shared --max-cost-usd ceiling is a hard bound; admission had read recorded spend only, so calls in flight went uncounted.

A provider stand-in replaces litellm's network call only; the runner's metered provider and the spend guard run for real
at the plan's Gemini prices.
"""

from __future__ import annotations

import threading

import pytest

pytest.importorskip("tau2")

import tau2.utils.llm_utils as llm_utils  # noqa: E402
from evals import tau2_runner  # noqa: E402
from tests.test_tau2_runner import _reply  # noqa: E402

from exchange_replay.tau2_gate.scoring import SpendGuard  # noqa: E402

PRICE_IN, PRICE_OUT = 1.5, 7.5  # the plan's Gemini 3.8 Flash prices per million tokens


def _one_reservation() -> float:
    return SpendGuard(1.0, PRICE_IN, PRICE_OUT, 0.0).bound(tau2_runner.MAX_INPUT_TOKENS)


def test_parallel_workers_never_hold_more_reservations_than_the_ceiling_and_waiting_calls_still_run(monkeypatch):
    held = threading.Condition()
    at_provider, peak, let_go = [0], [0], threading.Event()

    def provider(*args, **kwargs):
        with held:
            at_provider[0] += 1
            peak[0] = max(peak[0], at_provider[0])
            held.notify_all()
        let_go.wait()
        with held:
            at_provider[0] -= 1
        return _reply(5_000, 200)

    monkeypatch.setattr(llm_utils, "completion", provider)
    # Room for two reservations of about $1.634 but not three; each settled call costs about $0.009.
    guard = SpendGuard(ceiling_usd=3.5, price_in=PRICE_IN, price_out=PRICE_OUT, reserve_usd=0.0)
    errors: list[BaseException] = []

    def worker():
        try:
            llm_utils.completion(model="gemini/gemini-3.8-flash", messages=[{"role": "user", "content": "x"}])
        except BaseException as exc:  # noqa: BLE001 - collected and asserted empty below
            errors.append(exc)

    with tau2_runner.metered_provider(guard, tau2_runner._Run()):
        threads = [threading.Thread(target=worker) for _ in range(4)]
        [t.start() for t in threads]
        with held:
            assert held.wait_for(lambda: at_provider[0] >= 2, timeout=10)
            # A third call has had time to reach the provider; a correct guard keeps it waiting however long this is.
            assert not held.wait_for(lambda: at_provider[0] > 2, timeout=0.5)
        let_go.set()
        [t.join(timeout=10) for t in threads]

    assert errors == [] and peak[0] == 2 and guard.calls == 4
    assert guard.spent == pytest.approx(4 * (5_000 * PRICE_IN + 200 * PRICE_OUT) / 1e6)


def _answer_billed():
    return _reply(5_000, 200)


def _answer_unknown():
    raise ConnectionError("provider down")


def _answer_rejected():
    import litellm

    raise litellm.BadRequestError("request too long", llm_provider="gemini", model="gemini-3.8-flash")


def _answer_daily_limit():
    import litellm

    raise litellm.RateLimitError("requests per day exceeded", llm_provider="gemini", model="gemini-3.8-flash")


@pytest.mark.parametrize("answer", [_answer_billed, _answer_unknown, _answer_rejected, _answer_daily_limit])
def test_every_way_a_call_ends_hands_its_reservation_back_so_a_call_needing_the_whole_ceiling_runs_next(monkeypatch,
                                                                                                       answer):
    answers = [answer, _answer_billed]
    monkeypatch.setattr(llm_utils, "completion", lambda *a, **k: answers.pop(0)())
    guard = SpendGuard(ceiling_usd=3.5, price_in=PRICE_IN, price_out=PRICE_OUT, reserve_usd=0.0)
    with tau2_runner.metered_provider(guard, tau2_runner._Run()):
        try:
            llm_utils.completion(model="gemini/gemini-3.8-flash", messages=[])
        except Exception:  # noqa: BLE001 - each failing answer surfaces as its own error; only the reservation matters
            pass
        assert guard.in_flight == 0 and guard.reserved == 0.0
        # Whatever the first call was charged, a leaked reservation would be counted here on top of it.
        guard.ceiling = guard.spent + _one_reservation()
        llm_utils.completion(model="gemini/gemini-3.8-flash", messages=[])

    assert answers == []


def test_a_conversation_waits_for_calls_in_flight_before_it_is_admitted():
    guard = SpendGuard(ceiling_usd=1.9, price_in=PRICE_IN, price_out=PRICE_OUT, reserve_usd=0.30)
    bound = guard.begin_call(tau2_runner.MAX_INPUT_TOKENS)  # about $1.634 held; the $0.30 reserve no longer fits
    answer: list[bool] = []
    starter = threading.Thread(target=lambda: answer.append(guard.may_start()))
    starter.start()
    starter.join(timeout=0.5)
    assert starter.is_alive() and answer == []

    guard.settle_call("agent", 5_000, 200, reserved=bound)
    starter.join(timeout=10)

    assert answer == [True]

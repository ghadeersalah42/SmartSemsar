import time
from concurrent.futures import ThreadPoolExecutor

from backend.agents.semsar_graph import build_graph_config
from backend.schema.contracts import (
    DEFAULT_MAX_REPAIR_ROUNDS,
    DEFAULT_RECURSION_LIMIT,
    NodeContract,
    apply_node_contract,
    retry_read_with_backoff,
)


def test_graph_config_and_recursion_limit():
    cfg = build_graph_config("test_thread_13", recursion_limit=5)
    assert cfg["configurable"]["thread_id"] == "test_thread_13"
    assert cfg["recursion_limit"] == 5
    assert DEFAULT_RECURSION_LIMIT == 25


def test_max_three_repair_rounds_per_node():
    contract = NodeContract(
        node_name="demo_node",
        reads={"user_query"},
        writes={"error_message"},
        max_repair_rounds=DEFAULT_MAX_REPAIR_ROUNDS,
    )

    @apply_node_contract(contract)
    def failing_node(state):
        raise RuntimeError("simulated failure")

    state = {"user_query": "شقة في التجمع", "repair_rounds": {}, "step_count": 0}
    for _ in range(5):
        out = failing_node(state)
        state.update(out)

    assert state["repair_rounds"]["demo_node"] == 3
    assert state["step_count"] == 5


def test_read_only_retry_with_backoff():
    calls = {"n": 0}

    def flaky_read():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("temporary read glitch")
        return ["prop_1", "prop_2"]

    res = retry_read_with_backoff(
        flaky_read,
        max_attempts=3,
        base_delay=0.05,
        operation_name="test_read",
    )
    assert res == ["prop_1", "prop_2"]
    assert calls["n"] == 3


from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

def test_timeout_on_slow_call():
    t0 = time.perf_counter()
    timed_out = False
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        ex.submit(lambda: time.sleep(2)).result(timeout=0.15)
    except (TimeoutError, FuturesTimeoutError):
        timed_out = True
    finally:
        ex.shutdown(wait=False)
    elapsed = time.perf_counter() - t0
    assert timed_out
    assert elapsed < 1.0


if __name__ == "__main__":
    test_graph_config_and_recursion_limit()
    test_max_three_repair_rounds_per_node()
    test_read_only_retry_with_backoff()
    test_timeout_on_slow_call()
    print("ALL 1.3 CHECKS PASSED!")
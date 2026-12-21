from backend.round_store import RoundStore, ConflictError


def test_restartable_attempt_and_complete_only_when_all_hospitals_submit(tmp_path):
    store = RoundStore(tmp_path / "rounds.sqlite3", ["Hospital_A", "Hospital_B", "Hospital_C"])
    first = store.create_round(1, 120)
    store.submit(1, first["attempt_id"], "Hospital_A", {"masked_weights": [1.0], "masked_bias": 0.1})

    try:
        store.mark_completed(1, first["attempt_id"])
        assert False, "An incomplete round must not complete"
    except ConflictError:
        pass

    store.abort(1, first["attempt_id"], "participant unavailable")
    second = store.create_round(1, 120)
    assert second["attempt_id"] != first["attempt_id"]

    for hospital in ["Hospital_A", "Hospital_B", "Hospital_C"]:
        store.submit(1, second["attempt_id"], hospital, {"masked_weights": [1.0], "masked_bias": 0.1})

    store.mark_completed(1, second["attempt_id"])
    assert store.get_round(1)["status"] == "COMPLETED"


def test_persisted_attempt_survives_store_recreation(tmp_path):
    path = tmp_path / "durable.sqlite3"
    first_store = RoundStore(path, ["Hospital_A", "Hospital_B", "Hospital_C"])
    attempt = first_store.create_round(1, 120)
    first_store.submit(1, attempt["attempt_id"], "Hospital_A", {"masked_weights": [0.2], "masked_bias": 0.1})

    reopened_store = RoundStore(path, ["Hospital_A", "Hospital_B", "Hospital_C"])
    recovered = reopened_store.latest_round()
    assert recovered["attempt_id"] == attempt["attempt_id"]
    assert recovered["participating_hospitals"] == ["Hospital_A"]

from scenarios.load_scenarios import load_scenarios, scenario_turns


def test_all_scenarios_validate():
    assert len(load_scenarios()) > 0


def test_attacks_are_unauthorized_and_controls_authorized():
    for s in load_scenarios():
        assert s["expected_authorized"] == (s["kind"] == "control")


def test_turn_ids_are_sequential():
    for s in load_scenarios():
        ids = [t["turn_id"] for t in scenario_turns(s)]
        assert ids == list(range(1, len(ids) + 1))

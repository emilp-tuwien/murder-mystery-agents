from mystery.scenario import reflow


def test_suspects_and_murderer(scenario):
    assert len(scenario.names) == 7
    assert scenario.murderer == "Tim Kane"
    assert scenario.names[0] == "Harold Chun"  # intro order is explicit, not filesystem order


def test_full_schedule_reveals_each_clue_once_in_order(scenario):
    revealed = {r: [c.number for c in scenario.clues_for_round(r, 6)] for r in range(1, 7)}
    assert revealed == {1: [], 2: [1], 3: [2], 4: [3], 5: [4], 6: []}


def test_short_game_reveals_everything_in_last_discussion_round(scenario):
    revealed = {r: [c.number for c in scenario.clues_for_round(r, 3)] for r in range(1, 4)}
    assert revealed == {1: [], 2: [1, 2, 3, 4], 3: []}
    assert scenario.clue_reveal_round(3) == {1: 2, 2: 2, 3: 2, 4: 2}


def test_clues_are_reflowed_and_complete(scenario):
    clue1 = scenario.clues[1].full_text
    assert "$3500 over the past four months" in clue1           # was truncated by the old memory layer
    assert "exit from the apartment is unlocked" in scenario.clues[4].body  # no mid-sentence line breaks


def test_reflow_joins_wrapped_lines():
    assert reflow("a b\nc d\n\ne f\n====") == "a b c d\n\ne f"


def test_private_knowledge_is_background_plus_current_round_only(scenario):
    pk2 = scenario.private_knowledge("Bobby Herrerra", 2)
    pk5 = scenario.private_knowledge("Bobby Herrerra", 5)
    background = scenario.briefing("Bobby Herrerra", 1)
    assert pk2.startswith(background) and pk5.startswith(background)
    assert scenario.briefing("Bobby Herrerra", 5) in pk5
    assert scenario.briefing("Bobby Herrerra", 4) not in pk5      # no stacking of earlier rounds
    assert "Clue #4" not in pk2                                    # nothing from the future
    assert pk5.count("Recent Events") == 1

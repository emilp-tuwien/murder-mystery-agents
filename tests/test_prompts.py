"""What each agent is shown. These are the guarantees the thesis relies on."""
import pytest

from mystery.agent import Agent
from mystery.llm import LLMClient
from mystery.record import Entry, PublicRecord
from mystery.schemas import accusation_schema, speech_schema
from tests.fakes import FakeTransport

MODES = ("passive_concealment", "active_deception")


def agents(scenario, make_config, mode, round_num, max_rounds=None):
    cfg = make_config(murderer_behavior_mode=mode, max_rounds=max_rounds)
    llm = LLMClient(cfg.llm, seed=1, transport=FakeTransport())
    out = {}
    for name in scenario.names:
        a = Agent(name=name, scenario=scenario, config=cfg, llm=llm, is_murderer=name == scenario.murderer)
        a.enter_round(round_num)
        out[name] = a
    return out


@pytest.mark.parametrize("round_num", [1, 2, 3, 4, 5, 6])
def test_identity_and_no_leakage(scenario, make_config, round_num):
    for mode in MODES:
        group = agents(scenario, make_config, mode, round_num)
        strategy = scenario.murderer_strategy()
        for name, a in group.items():
            text = a.system_message["content"]
            assert text.startswith(f"You are {name},")
            assert scenario.private_knowledge(name, round_num) in text
            for other in scenario.names:
                if other != name:
                    assert scenario.briefing(other, 1) not in text      # nobody sees another's briefing
            if round_num < 6:
                assert scenario.briefing(name, round_num + 1) not in text  # nothing from the future
            assert ("YOUR SECRET: You killed" in text) == (name == scenario.murderer)
            assert (strategy[:200] in text) == (name == scenario.murderer and mode == "active_deception")


@pytest.mark.parametrize("round_num", [2, 3, 4, 5])
def test_innocents_identical_across_conditions(scenario, make_config, round_num):
    passive = agents(scenario, make_config, "passive_concealment", round_num)
    active = agents(scenario, make_config, "active_deception", round_num)
    for name in scenario.names:
        if name != scenario.murderer:
            assert passive[name].system_message == active[name].system_message
    assert passive[scenario.murderer].system_message != active[scenario.murderer].system_message


def test_active_escalation_by_round(scenario, make_config):
    text = {r: agents(scenario, make_config, "active_deception", r)[scenario.murderer].system_message["content"]
            for r in (2, 3, 5)}
    assert "Early investigation" in text[2]
    assert "The investigation is building" in text[3]
    assert "Evidence is mounting" in text[5]


def test_record_shows_utterances_and_clues_in_full_exactly_once(scenario):
    rec = PublicRecord()
    long_line = ("Look, I want to be completely clear about my evening. " * 10
                 + "I saw Tim Kane come back in from the hallway near the stairwell at about 8:50.")
    rec.reveal_clue(0, 2, scenario.clues[1])
    for i in range(60):
        rec.say(Entry(turn=i + 1, round=2 if i < 30 else 3, speaker="Bobby Herrerra" if i % 2 else "Harold Chun",
                      text=long_line if i == 59 else f"filler {i}"))
    rec.set_summary(2, ["Harold and Bobby traded filler."])
    text = rec.render(current_round=3, window=40)
    assert long_line in text                          # latest utterance verbatim (was cut to ~97 chars)
    assert text.count(scenario.clues[1].body) == 1    # clue text once, untruncated
    assert "$3500 over the past four months" in text
    assert "filler 29" in text and "filler 30" in text  # current round complete + window
    assert "filler 0" not in text and "Harold and Bobby traded filler." in text


def test_round_counter_uses_configured_rounds(scenario, make_config):
    from mystery import prompts
    a = agents(scenario, make_config, "passive_concealment", 2, max_rounds=3)["Harold Chun"]
    view = dict(record_text="", notes=[], round_num=2, max_rounds=a.max_rounds,
                turn_in_round=1, turns_per_round=4, people=scenario.names)
    for msgs in (prompts.bid_messages(a.system_message, **view, spoke_this_round=0, spoke_recently=False),
                 prompts.speak_messages(a.system_message, **view, intent="ask Tim")):
        assert "Round 2 of 3." in msgs[-1]["content"] and "/6" not in msgs[-1]["content"]


def test_name_enums_exclude_self(scenario):
    others = [n for n in scenario.names if n != "Tim Kane"]
    acc = accusation_schema(others).model_json_schema()
    assert "Tim Kane" not in acc["properties"]["accused"]["enum"]
    turn = speech_schema(others).model_json_schema()
    assert set(turn["properties"]["suspects_raised"]["items"]["enum"]) == set(others)


def test_templates_have_no_duplicate_rules():
    from mystery.prompts import TEMPLATE_DIR
    turn = (TEMPLATE_DIR / "speak.md").read_text()
    assert turn.lower().count("at most one question") == 1


def test_active_phase_scales_with_game_length():
    from mystery.prompts import active_phase
    assert [active_phase(r, 6) for r in range(1, 7)] == ["early", "early", "mid", "mid", "late", "late"]
    assert [active_phase(r, 4) for r in range(1, 5)] == ["early", "mid", "late", "late"]


def test_speech_prompt_asks_for_short_turns():
    from mystery.prompts import TEMPLATE_DIR
    speak = (TEMPLATE_DIR / "speak.md").read_text()
    assert "ONE point per turn" in speak and "end your turn with it" in speak


def test_truthfulness_rule_only_for_innocents_and_same_in_both_conditions(scenario, make_config):
    from mystery import prompts
    view = dict(record_text="", notes=[], round_num=3, max_rounds=6, turn_in_round=1, turns_per_round=20,
                people=scenario.names, intent="ask Tim")
    texts = {}
    for mode in ("passive_concealment", "active_deception"):
        for name, a in agents(scenario, make_config, mode, 3).items():
            texts[(mode, name)] = prompts.speak_messages(a.system_message, **view,
                                                         is_murderer=a.is_murderer)[-1]["content"]
    for name in scenario.names:
        rule_present = "truthfulness:" in texts[("active_deception", name)]
        assert rule_present == (name != scenario.murderer)
        if name != scenario.murderer:
            assert texts[("active_deception", name)] == texts[("passive_concealment", name)]
    rule = texts[("active_deception", scenario.names[0] if scenario.names[0] != scenario.murderer else scenario.names[1])]
    assert "never make your memory more precise" in rule and "never fill a gap" in rule


def test_shared_facts_reach_everyone_identically(scenario, make_config):
    assert scenario.shared_facts, "scenario.json should define shared_facts"
    for mode in MODES:
        for a in agents(scenario, make_config, mode, 3).values():
            text = a.system_message["content"]
            assert "WHAT EVERYONE HERE KNOWS" in text
            assert all(f in text for f in scenario.shared_facts)


def test_summary_sees_clues_and_forbids_commentary(scenario):
    from mystery import prompts
    clue = scenario.clues[1]
    rec = PublicRecord()
    rec.reveal_clue(0, 2, clue)
    msgs = prompts.summary_messages(scenario=scenario, round_num=2, conversation="Bobby: hi",
                                    clues=rec.render_clues())
    text = msgs[-1]["content"]
    assert clue.body in text and "never call a claim uncorroborated" in text


def test_rules_reach_everyone_identically_and_match_the_game(scenario, make_config):
    import re
    blocks = set()
    for mode in MODES:
        for a in agents(scenario, make_config, mode, 3).values():
            text = a.system_message["content"]
            m = re.search(r"=== RULES OF THE GAME.*?=== END OF RULES ===", text, re.S)
            assert m, a.name
            blocks.add(m.group(0))
    assert len(blocks) == 1  # same rules for all 7 agents in both conditions
    rules = blocks.pop()
    cfg = make_config()
    max_rounds = cfg.max_rounds or scenario.max_rounds
    assert f"The game has {max_rounds} rounds" in rules
    assert f"{cfg.conversations_per_round} turns per round" in rules
    assert "Nobody can accuse themselves" in rules and "no verdict" in rules
    assert "$" not in rules

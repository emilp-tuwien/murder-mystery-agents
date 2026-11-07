"""clean_utterance removes narration artefacts and nothing else."""
import pytest

from mystery.text import clean_utterance

ALIASES = {"Harold Chun": ["professor", "dr. chun"]}


@pytest.mark.parametrize("raw, expected", [
    # content that must survive
    ("One question: where were you at nine?", "One question: where were you at nine?"),
    ("I was in the study (around 9 pm) with Pauline.", "I was in the study (around 9 pm) with Pauline."),
    ('Louis said "pay up or die" to Rick.', 'Louis said "pay up or die" to Rick.'),
    ("The file was report_final.pdf.", "The file was report_final.pdf."),
    ("Harold: you saw me by the stairs.", "Harold: you saw me by the stairs."),   # addressing someone
    ("I said “no” to him.", 'I said "no" to him.'),                                # curly -> straight
    # artefacts that must go
    ("Tim Kane: I was there.", "I was there."),
    ("Tim says: I was there.", "I was there."),
    ("(sighs) Fine.", "Fine."),
    ("Fine. *looks at Louis*", "Fine."),
    ("(nervously) Tim Kane: I left at nine.", "I left at nine."),
    ('"I was at the party."', "I was at the party."),
    ("**Louis**, where were you?", "Louis, where were you?"),
])
def test_clean_utterance(raw, expected):
    assert clean_utterance(raw, "Tim Kane") == expected


def test_own_alias_label_is_removed():
    assert clean_utterance("Professor: I was upstairs.", "Harold Chun", ALIASES) == "I was upstairs."

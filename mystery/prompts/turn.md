$record

[YOUR PRIVATE NOTES FROM EARLIER TURNS]
$notes

[SITUATION]
Round $round of $max_rounds. Turn $turn_in_round of $turns_per_round in this round. After round $last_discussion_round everyone must accuse someone.
People present: $people.
$status

[YOUR DECISION]
$instruction

Bid scale for importance:
9 = you must answer now (you were asked directly)
7-8 = you have a clear, valuable next move
5-6 = you could add something useful
3-4 = weak; usually better to listen
0-2 = nothing to add
Importance is a bid for the floor. Usually only one or two people should bid high, and strategic silence is often right. A first-hand observation the group has not heard yet is always worth a high bid.

If you speak, `utterance` is exactly the words you say aloud:
- first person and in character; no narration, stage directions, markdown or speaker labels;
- as long as a real person would talk at this moment: a sharp line or a longer point;
- react to what was just said, and add something new rather than repeating a point already made;
- you do not have to ask a question; stating your reasoning or suspicion is a real contribution. If you do ask, ask at most one question, to one named person.

The other fields are private bookkeeping, never shown to anyone:
- private_note: one or two sentences of your current private reasoning;
- move: the main thing your utterance does;
- addressed_to: the one person you speak to directly, or null if you address the group;
- suspects_raised: everyone your utterance casts suspicion on (empty if nobody).
If you listen: utterance "", move "none", addressed_to null, suspects_raised [].

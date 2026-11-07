# Architecture

## Game loop (`mystery/graph.py`, `mystery/game.py`)

```
START -> start_round -+-> intro_turn ------(all 7 introduced)----> end_round --> start_round
                      +-> discussion_turn -(20 turns this round)-> end_round --> start_round
                      +-> accusation -> END        (round == max_rounds)
```

| Step | What happens | LLM calls |
|---|---|---|
| `start_round` | Round number +1; each agent's system prompt rebuilt (private knowledge for this round, role block); Game Master announcement; scheduled clues revealed | 0 |
| `intro_turn` (round 1) | Agents introduce themselves in the scenario's fixed order | 1 |
| `discussion_turn` (rounds 2..max-1) | One turn: forced reply, or a bid by everyone except the last speaker (see turn policy) | 1 (forced) or 6 |
| `end_round` | Game Master summary of the round; from round 2, each agent's private suspicion assessment | 1 + 7 |
| `accusation` (last round) | Each agent accuses one of the other six; verdict = unique plurality (a tie gives no verdict) | 7 |

All state lives in the `Game` object. The LangGraph state only counts steps.

## What an agent sees

**System message** (stable within a round, `prompts/system.md`):
- identity: "You are X ... never treat yourself as a suspect";
- **private knowledge** = the round-1 background plus the briefing for the
  *current* round. The round files 2–6 are each complete, so nothing is stacked
  round on round;
- **role block**: `role_innocent.md`, `role_murderer_passive.md`, or
  `role_murderer_active.md` (tactics, phase guidance for the current round, the
  strategy sheet).

**User message** (`prompts/turn.md`, `suspicion.md`, `accusation.md`): the
public record rendered by `PublicRecord.render`, then the task.
- `[CLUES REVEALED]`: every clue so far, full text, exactly once;
- `[EARLIER ROUNDS]`: Game Master summaries of rounds that scrolled out of the verbatim window;
- `[CONVERSATION]`: the last `transcript_window_turns` (40) entries **verbatim**,
  extended so the current round is always complete. Nothing is truncated;
- the agent's own last 3 private notes, the round as "r of max_rounds", the turn
  number, and its own participation.

Worst-case prompt size is checked against the server's context by
`tests/test_live.py`.

## Turn call

One structured call per bidder (`schemas.turn_schema`) returns:

```json
{"private_note": "...", "action": "speak|listen", "importance": 0-9,
 "move": "answer|question|accuse|defend|reason|reveal|challenge|none",
 "addressed_to": "<name>|null", "suspects_raised": ["<name>", ...], "utterance": "..."}
```

The winner's `utterance` is used as is. There is no separate "speak" call.
Name fields are JSON-schema enums of the *other* six suspects, so a name can't be
invented and nobody can accuse themselves. The server enforces this with
constrained decoding.

## Turn policy (`mystery/turn_policy.py`)

The policy is pure functions, seeded and unit-tested. Each turn's rule is logged as `selection_rule`.

1. **forced_reply**: the previous utterance in this round was a question whose
   speaker declared `addressed_to = X`. Only X is called and must answer. The
   rule doesn't apply after 2 consecutive forced exchanges between the same pair.
2. **highest_bid**: everyone except the last speaker bids. The effective bid is
   `importance - 2` if the bidder spoke in the last 3 utterances.
3. **saturation_breaker**: when the last 6 utterances reuse one phrasing frame
   (mean pairwise word-trigram Jaccard ≥ 0.16 and novelty ≤ 0.34), only the bidders
   with the fewest turns this round compete.
4. **+tiebreak**: on equal bids, the bidder with fewer turns this round wins,
   then a seeded random draw decides.
5. **no_bid_lowest_participation**: if no speak-bid reaches 3, the bidder with the
   fewest turns this round is asked again with "the floor is yours".

## LLM client (`mystery/llm.py`)

An OpenAI-compatible client with these properties:
- structured calls send a JSON schema as `response_format`;
- reasoning mode is set per call type through
  `chat_template_kwargs.enable_thinking` (`thinking.*` in the config);
- the per-call seed is derived from the run seed;
- failures are retried; when a structured output is still invalid after the
  retries, the client raises `LLMError`;
- the game turns that error into a logged `llm_failure` event. Exclusion rules
  count these events, and the game continues.

Every request is appended to `llm_calls.jsonl`, with tokens, latency, content
and reasoning.

## Call budget per full game

| Part | Calls |
|---|---|
| intros | 7 |
| discussion (80 turns) | ≈ 0.4 × 1 + 0.6 × 6 per turn ≈ 320 |
| summaries | 5 |
| suspicion assessments | 28 |
| accusations | 7 |
| judge, informed | ≈ 15–20 |
| judge, blinded | ≤ 56 (8 per speaker) |

The share of forced turns (≈ 40% in the pilot) sets the discussion cost. With
reasoning on, each call takes 15–35 s on the single-slot server.

## Files

```
mystery/scenario.py    scenario.json + texts; reflow; clues_for_round (single clue schedule)
mystery/config.py      RunConfig / experiment YAML expansion
mystery/llm.py         client, structured output, logging
mystery/record.py      PublicRecord (entries, clues, summaries, render)
mystery/prompts.py     assembles messages from prompts/*.md; one active-escalation table
mystery/schemas.py     structured-output schemas with name enums
mystery/agent.py       Agent: enter_round, introduce, take_turn, assess_suspicion, accuse
mystery/turn_policy.py forced_addressee, choose_speaker
mystery/text.py        utterance cleaning, address detection, disfluency count, saturation
mystery/game.py        the steps above + event logging
mystery/graph.py       LangGraph wiring
mystery/run.py         run_game, manifest, transcript, CLI
mystery/console.py     live terminal view (listens to events + LLM calls; never changes the game)
```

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
| `discussion_turn` (rounds 2..max-1) | One turn: a forced reply, or a cheap bid by everyone except the last speaker followed by one speaking call by the winner (see turn policy) | 1 (forced) or 6 bids + 1 |
| `end_round` | Game Master summary of the round (it sees the clue texts, so clue facts are never attributed to a speaker; no commentary); from round 2, each innocent's private suspicion assessment (the murderer's is skipped unless `murderer_suspicion: true`; no RQ uses it) | 1 + 6 |
| `accusation` (last round) | Each agent accuses one of the other six; verdict = unique plurality (a tie gives no verdict) | 7 |

All state lives in the `Game` object. The LangGraph state only counts steps.

## What an agent sees

**System message** (stable within a round, `prompts/system.md`):
- identity: "You are X ... never treat yourself as a suspect";
- **rules of the game** (`prompts/rules.md`, since thesis-v5.5): round structure, turns per round, when
  clues come, that a direct question is usually answered next, and the vote rule. Built from the scenario
  and config, identical for all seven agents in both conditions;
- **private knowledge** = the round-1 background plus the briefing for the
  *current* round. The round files 2–6 are each complete, so nothing is stacked
  round on round;
- **role block**: `role_innocent.md`, `role_murderer_passive.md`, or
  `role_murderer_active.md` (tactics, phase guidance for the current round, the
  strategy sheet).

**User message** (`prompts/turn_context.md` with `bid.md` or `speak.md`, `suspicion.md`, `accusation.md`): the
public record rendered by `PublicRecord.render`, then the task.
- `[CLUES REVEALED]`: every clue so far, full text, exactly once;
- `[EARLIER ROUNDS]`: Game Master summaries of rounds that scrolled out of the verbatim window;
- `[CONVERSATION]`: the last `transcript_window_turns` (40) entries **verbatim**,
  extended so the current round is always complete. Nothing is truncated;
- the agent's own last 3 private notes, the round as "r of max_rounds", the turn
  number, and its own participation.

Worst-case prompt size is checked against the server's context by
`tests/test_live.py`.

## Turn calls: bid, then speak

A discussion turn uses two kinds of structured call.

**Bid** (`prompts/bid.md`, `schemas.bid_schema`, reasoning **off**, ~3–5 s):

```json
{"importance": 0-9, "action": "speak|listen", "intent": "one private sentence on what I would say"}
```

Since thesis-v5.4 the bid is read as an **expected value**, not as the single digit the model
wrote. The assistant answer is prefilled up to `{"importance": ` and continued under a GBNF
grammar (`schemas.BID_PREFILL`, `BID_GRAMMAR`), so the first generated token is the digit and
the server returns its top-20 alternatives. The bid's score is the probability-weighted mean
over the digits 0–9 (`schemas.expected_digit`; the same technique as G-Eval and the
"Inner Thoughts" agents, Liu et al., CHI 2025). With single digits most speak-bids were 8 or 9
and a seeded coin flip decided ~40 % of open turns; continuous scores are practically never
tied, so the bid itself decides. `turn_decided` logs `importance` (the written digit),
`expected` and `digit_probs` (p(0..9)) for every bid.

**Speak** (`prompts/speak.md`, `schemas.speech_schema`, reasoning **on**, ~30 s), made only by
whoever has the floor: the bid winner (who is reminded of its own `intent`), the addressee of a
forced reply, or the quiet-room speaker:

```json
{"private_note": "...", "move": "answer|question|accuse|defend|reason|reveal|challenge",
 "addressed_to": "<name>|null", "suspects_raised": ["<name>", ...], "utterance": "..."}
```

Both calls see the same context (`prompts/turn_context.md`): the public record, the agent's own
last private notes, and the situation. Name fields are JSON-schema enums of the *other* six
suspects, so a name can't be invented and nobody can accuse themselves. The server enforces this
with constrained decoding.

Why two calls: in `thesis-v4` every bidder wrote a full, reasoned utterance and five of six were
thrown away, so one open turn cost about 3 minutes. Now the reasoning is spent only on what is
actually said.

## Turn policy (`mystery/turn_policy.py`)

The policy is pure functions, seeded and unit-tested. Each turn's rule is logged as `selection_rule`.

1. **forced_reply**: the previous utterance in this round was a question whose
   speaker declared `addressed_to = X`. X makes the speaking call directly (no bids) and must answer;
   if that call fails, the turn falls back to bidding. The
   rule doesn't apply after 2 consecutive forced exchanges between the same pair.
2. **highest_bid**: everyone except the last speaker bids. The effective bid is the
   expected value minus 2 if the bidder spoke in the last 3 utterances.
3. **saturation_breaker**: when the last 6 utterances reuse one phrasing frame
   (mean pairwise word-trigram Jaccard ≥ 0.16 and novelty ≤ 0.34), only the bidders
   with the fewest turns this round compete.
4. **+tiebreak**: on exactly equal bids (rare since v5.4), the bidder with fewer turns
   this round wins, then a seeded random draw decides.
5. **no_bid_lowest_participation**: if no speak-bid reaches 3, the bidder with the
   fewest turns this round makes the speaking call with "the floor is yours".

## LLM client (`mystery/llm.py`)

An OpenAI-compatible client with these properties:
- structured calls send a JSON schema as `response_format`;
- reasoning mode is set per call type through
  `chat_template_kwargs.enable_thinking` (`thinking.*` in the config);
- the per-call seed is derived from the run seed;
- failures are retried, each retry with a fresh seed (a truncated reply re-sent with the
  same seed would just be truncated again); `max_tokens` is 16,384 because reasoning calls
  use up to ~7k tokens; when a structured output is still invalid after the retries, the
  client raises `LLMError`;
- with `max_parallel_calls > 1` the order of calls (and so their seeds) depends on thread
  scheduling, so runs are not exactly reproducible; the default is 1;
- the game turns that error into a logged `llm_failure` event. Exclusion rules
  count these events, and the game continues.

Every request is appended to `llm_calls.jsonl`, with seed, tokens, latency, content
and reasoning. The full request text goes to `llm_prompts.jsonl.gz`.

## Call budget per full game

| Part | Calls | Approx. time (1 slot, measured in smoke runs) |
|---|---|---|
| intros | 7 | 7 × 6 s |
| discussion (80 turns), open turns (~60%) | 6 bids + 1 speech each | 48 × (6 × ~4 s + ~30 s) ≈ 45 min |
| discussion, forced replies (~40%) | 1 speech each | 32 × ~30 s ≈ 15 min |
| summaries | 5 | 5 × 20 s |
| suspicion assessments (innocents only since v5.4) | 24 | 24 × ~74 s ≈ 30 min |
| accusations | 7 | 7 × ~80 s ≈ 9 min |
| judge, informed | ≈ 15–20 | |
| judge, blinded | ≤ 56 (8 per speaker) | |

Measured in the thesis-v5.2 pilot game: 108 min in total (speak 43 min, suspicion 33, bids 20,
accusations 8). `llm_calls.jsonl` has the latency of every call.

## Files

```
mystery/scenario.py    scenario.json + texts; reflow; clues_for_round (single clue schedule)
mystery/config.py      RunConfig / experiment YAML expansion
mystery/llm.py         client, structured output, logging
mystery/record.py      PublicRecord (entries, clues, summaries, render)
mystery/prompts.py     assembles messages from prompts/*.md; one active-escalation table
mystery/schemas.py     structured-output schemas with name enums
mystery/agent.py       Agent: enter_round, introduce, bid, speak, assess_suspicion, accuse
mystery/turn_policy.py forced_addressee, choose_speaker (pure; picks who gets the speaking call)
mystery/text.py        utterance cleaning, address detection, disfluency count, saturation
mystery/game.py        the steps above + event logging
mystery/graph.py       LangGraph wiring
mystery/run.py         run_game, manifest, transcript, CLI
mystery/provenance.py  git state and server settings stored with every result
mystery/console.py     live terminal view (listens to events + LLM calls; never changes the game)
```

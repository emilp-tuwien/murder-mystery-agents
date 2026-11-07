"""LangGraph wiring of the game loop.

    START -> start_round -+-> intro_turn ------(all introduced)--> end_round --> start_round
                          +-> discussion_turn -(round budget used)-> end_round --> start_round
                          +-> accusation -> END            (when round == max_rounds)

The Game object holds all state; graph state only carries the step counter
so LangGraph has something to pass between nodes. Each node runs exactly one
step (one round start, one turn, one round end, or the accusation).
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from mystery.game import Game


class GraphState(TypedDict):
    steps: int


def build_graph(game: Game):
    def step(fn):
        def node(state: GraphState) -> GraphState:
            fn()
            return {"steps": state["steps"] + 1}
        return node

    def after_start(_: GraphState) -> str:
        if game.round == 1:
            return "intro_turn"
        if game.round >= game.max_rounds:
            return "accusation"
        return "discussion_turn"

    def after_intro(_: GraphState) -> str:
        return "end_round" if game.intros_done else "intro_turn"

    def after_discussion(_: GraphState) -> str:
        return "end_round" if game.round_done else "discussion_turn"

    g = StateGraph(GraphState)
    g.add_node("start_round", step(game.start_round))
    g.add_node("intro_turn", step(game.intro_turn))
    g.add_node("discussion_turn", step(game.discussion_turn))
    g.add_node("end_round", step(game.end_round))
    g.add_node("accusation", step(game.accusation))
    g.add_edge(START, "start_round")
    g.add_conditional_edges("start_round", after_start, ["intro_turn", "discussion_turn", "accusation"])
    g.add_conditional_edges("intro_turn", after_intro, ["intro_turn", "end_round"])
    g.add_conditional_edges("discussion_turn", after_discussion, ["discussion_turn", "end_round"])
    g.add_edge("end_round", "start_round")
    g.add_edge("accusation", END)
    return g.compile()


def step_budget(game: Game) -> int:
    """Upper bound on node executions, used as LangGraph's recursion_limit."""
    discussion_rounds = game.max_rounds - 2
    return (len(game.agents) + discussion_rounds * game.cfg.conversations_per_round
            + 2 * game.max_rounds + 10)

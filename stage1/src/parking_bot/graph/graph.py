"""Graph wiring.

START -> guard_input -(blocked)-> END
                     -(ok)-> classify_intent -> info:        retrieve -> info_agent <-> info_tools
                                             -> reservation: reservation
                                             -> smalltalk:   smalltalk
      ... -> guard_output -> END
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from parking_bot.graph.nodes import (
    ChatbotNodes,
    GraphDependencies,
    route_after_agent,
    route_after_guard,
    route_intent,
)
from parking_bot.graph.state import ChatState


def build_graph(
    deps: GraphDependencies, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    nodes = ChatbotNodes(deps)
    graph = StateGraph(ChatState)

    graph.add_node("guard_input", nodes.guard_input)
    graph.add_node("classify_intent", nodes.classify_intent)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("info_agent", nodes.info_agent)
    graph.add_node("info_tools", ToolNode(nodes.tools))
    graph.add_node("reservation", nodes.reservation)
    graph.add_node("smalltalk", nodes.smalltalk)
    graph.add_node("guard_output", nodes.guard_output)

    graph.add_edge(START, "guard_input")
    graph.add_conditional_edges(
        "guard_input", route_after_guard, {"blocked": END, "ok": "classify_intent"}
    )
    graph.add_conditional_edges(
        "classify_intent",
        route_intent,
        {"info": "retrieve", "reservation": "reservation", "smalltalk": "smalltalk"},
    )
    graph.add_edge("retrieve", "info_agent")
    graph.add_conditional_edges(
        "info_agent", route_after_agent, {"tools": "info_tools", "done": "guard_output"}
    )
    graph.add_edge("info_tools", "info_agent")
    graph.add_edge("reservation", "guard_output")
    graph.add_edge("smalltalk", "guard_output")
    graph.add_edge("guard_output", END)

    return graph.compile(checkpointer=checkpointer)

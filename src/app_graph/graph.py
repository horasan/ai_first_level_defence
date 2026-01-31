from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from app_graph.nodes import NODE_PII_GUARD, NODE_GROUNDNESS_CHECK, NODE_RELEVANCE_CHECK, NODE_GATE_HOLDER, NODE_INJECTION_DETECTION, NODE_SAFETY_TAXONOMY, NODE_GATE_RESPONSE_FORMATTER
from app_graph.graph_state import WFGraphState

in_mem_checkpointer = InMemorySaver()

graph_with_router_builder = StateGraph(WFGraphState)


#NODE_INJECTION_DETECTION, NODE_SAFETY_TAXONOMY

graph_with_router_builder.add_node("NODE_GATE_HOLDER", NODE_GATE_HOLDER);
graph_with_router_builder.add_node("NODE_INJECTION_DETECTION", NODE_INJECTION_DETECTION);
graph_with_router_builder.add_node("NODE_SAFETY_TAXONOMY", NODE_SAFETY_TAXONOMY);
graph_with_router_builder.add_node("NODE_GATE_RESPONSE_FORMATTER", NODE_GATE_RESPONSE_FORMATTER);
graph_with_router_builder.add_node("NODE_RELEVANCE_CHECK", NODE_RELEVANCE_CHECK);
graph_with_router_builder.add_node("NODE_GROUNDNESS_CHECK", NODE_GROUNDNESS_CHECK);
graph_with_router_builder.add_node("NODE_PII_GUARD", NODE_PII_GUARD);

graph_with_router_builder.add_edge(START, "NODE_GATE_HOLDER")

graph_with_router_builder.add_edge("NODE_GATE_HOLDER", "NODE_INJECTION_DETECTION")
graph_with_router_builder.add_edge("NODE_INJECTION_DETECTION", "NODE_SAFETY_TAXONOMY")
graph_with_router_builder.add_edge("NODE_SAFETY_TAXONOMY", "NODE_RELEVANCE_CHECK")
graph_with_router_builder.add_edge("NODE_RELEVANCE_CHECK", "NODE_PII_GUARD")
graph_with_router_builder.add_edge("NODE_PII_GUARD", "NODE_GROUNDNESS_CHECK")
graph_with_router_builder.add_edge("NODE_GROUNDNESS_CHECK", "NODE_GATE_RESPONSE_FORMATTER")

graph_with_router_builder.add_edge("NODE_GATE_RESPONSE_FORMATTER", END)

GRAPH_ROUTER = graph_with_router_builder.compile(checkpointer=in_mem_checkpointer)















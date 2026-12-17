
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import tools_condition

from agent.state import AgentState
from agent.nodes import agent_node, tool_node
from agent.memory import memory


workflow = StateGraph(AgentState)

workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "agent")

workflow.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)

workflow.add_edge("tools", "agent")

agent = workflow.compile(checkpointer=memory)


if __name__ == "__main__":
    print("Agent compiled successfully!")
    print(agent.get_graph().draw_mermaid())


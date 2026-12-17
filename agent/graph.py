
from langchain_community import memory
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import tools_condition

from agent.state import AgentState
from agent.nodes import agent_node, tool_node


# Create the graph

workflow = StateGraph(AgentState)


# Register nodes

workflow.add_node("agent", agent_node)

workflow.add_node("tools", tool_node)


# Define the starting point

workflow.add_edge(START, "agent")


# Conditional routing

workflow.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)


# Return tool results to the agent

workflow.add_edge("tools", "agent")


# Compile the graph

agent = workflow.compile()

graph = workflow.compile(checkpointer=memory)


# Independent testing

if __name__ == "__main__":

    print("LangGraph agent compiled successfully!")

    print(agent.get_graph().draw_mermaid())

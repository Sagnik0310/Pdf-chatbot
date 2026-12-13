
from langchain_core.messages import HumanMessage
from langchain_core.messages import AIMessage
from langchain_core.messages import ToolMessage

from agent.graph import agent


def main():

    print("=" * 60)
    print("MULTI-TOOL AGENTIC RAG SYSTEM")
    print("=" * 60)

    print("Enter 'exit' to terminate the session.")

    while True:

        query = input("\nUser: ").strip()

        if query.lower() in ["exit", "quit"]:

            print("Session terminated.")
            break

        if not query:
            continue

        try:

            # Invoke the LangGraph agent

            result = agent.invoke(
                {
                    "messages": [
                        HumanMessage(content=query)
                    ]
                },
                config={
                    "recursion_limit": 25
                }
            )

            print("\n" + "=" * 60)
            print("AGENT EXECUTION DETAILS")
            print("=" * 60)

            # Display tool selection

            for message in result["messages"]:

                if isinstance(message, AIMessage):

                    for call in message.tool_calls:

                        print("\nTool selected:", call["name"])

                        print("Arguments:", call["args"])

                elif isinstance(message, ToolMessage):

                    print("\nTool executed:", message.name)

                    print("Output preview:")

                    print(str(message.content)[:500])

            # Display final response

            print("\n" + "=" * 60)
            print("FINAL RESPONSE")
            print("=" * 60)

            print(result["messages"][-1].content)

        except Exception as e:

            print("\nExecution error:", str(e))


if __name__ == "__main__":

    main()

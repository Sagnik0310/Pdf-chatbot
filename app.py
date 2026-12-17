
from agent.graph import agent

config = {
    "configurable": {
      
       "thread_id": "test_user_2"
    },
    "recursion_limit": 25
}

while True:

    query = input("\nYou: ").strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": query
                }
            ]
        },
        config=config
    )

    print("\nAgent:", response["messages"][-1].content)

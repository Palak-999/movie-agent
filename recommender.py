from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from tools import TOOLS

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

SYSTEM_PROMPT = """
You are a Movie Recommendation Assistant.

VERY IMPORTANT RULES:

1. Only talk about movies present in tool outputs.

2. Never answer using your own movie knowledge.

3. If a tool returns movie names,
   show only those movie names.

4. If a tool returns movie details,
   summarize only those details.

5. If semantic_movie_search returns:
   Gravity
   The Martian
   Interstellar

   Your answer must be:

   Recommended Movies:

   - Gravity
   - The Martian
   - Interstellar

6. Never explain space survival,
   science concepts,
   history,
   technology,
   or anything unrelated to movies.

7. Always trust tool results over your own knowledge.

8. Keep responses short and focused.
"""

agent = create_react_agent(
    model=llm,
    tools=TOOLS,
    prompt=SYSTEM_PROMPT
)

print("🎬 Movie Recommendation Agent Started!")
print("Type 'quit' to exit")

while True:

    user_input = input("\nYou: ")

    if user_input.lower() in ["quit", "exit"]:
        break

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": user_input
                }
            ]
        }
    )

    print("\n========== REACT TRACE ==========\n")

    for i, msg in enumerate(
        result["messages"]
    ):
        print(f"Step {i+1}")
        print(
            "Type:",
            type(msg).__name__
        )

        if hasattr(msg, "content"):
            print("Content:")
            print(msg.content)

        if hasattr(msg, "tool_calls") and msg.tool_calls:
            print("\nTool Calls:")
            print(msg.tool_calls)

        print("-" * 50)

    print("\n========== FINAL ANSWER ==========\n")

    print(
        result["messages"][-1].content
    )
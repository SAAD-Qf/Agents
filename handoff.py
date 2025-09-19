from agents import (
    Agent,
    set_tracing_disabled,
    RunConfig,
    Runner,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    Handoff,
    RunContextWrapper
)
from pydantic import BaseModel
import os
import asyncio
from dotenv import load_dotenv

# ---------------------------
# 🌍 Load environment variables
# ---------------------------
load_dotenv()
set_tracing_disabled(disabled=True)

# 🔑 Get API key
key = os.getenv("OPEN_ROUTER_API_KEY")

# ---------------------------
# 🤖 Setup OpenAI client
# ---------------------------
client = AsyncOpenAI(
    api_key=key,
    base_url="https://openrouter.ai/api/v1",
)

# ---------------------------
# ⚙️ Configure model
# ---------------------------
model = OpenAIChatCompletionsModel(
    openai_client=client,
    model="deepseek/deepseek-chat-v3.1:free"
)

con = RunConfig(
    model=model,
    tracing_disabled=True
)

# ---------------------------
# 🎼 Create Pydantic Schema for Handoff
# ---------------------------
class UserSinging(BaseModel):
    input: str

schema = UserSinging.model_json_schema()
schema["additionalProperties"] = False  # 🚫 Disallow extra fields

# ---------------------------
# 🎤 Handoff Function
# ---------------------------
async def on_invoke(ctx: RunContextWrapper[UserSinging], input: str):
    return singing

# ---------------------------
# 🎤 Singing Handoff
# ---------------------------
Sing_ing = Handoff(
    agent_name="singing_agent",                 # 🔗 Agent to hand off to
    tool_name="singing_agent",                  # 📛 Tool identifier
    tool_description="A tool to create songs based on the story provided.",
    input_json_schema=schema,                   # 📝 Validate input format
    on_invoke_handoff=on_invoke                 # 🔔 Callback when invoked
)

# ---------------------------
# ✍️ Writer Agent
# ---------------------------
writer = Agent(
    name="writer_agent",
    instructions="You are a creative writer. Write a short story about a person based on the details provided.",
    handoff_description="You are a writer agent. Your task is to perform writing tasks on the user details."
)

# ---------------------------
# 🎶 Singer Agent
# ---------------------------
singing = Agent(
    name="singing_agent",
    instructions="You are a singer. Create a short song based on the story provided.",
    handoff_description="You are a singer agent. Your task is to write songs."
)

# ---------------------------
# 🩺 Triage Agent
# ---------------------------
triage = Agent(
    name="triage_agent",
    instructions="""
    You are a triage agent. 
    - If the user wants a story → hand off to writer_agent.
    - If the user wants a song → hand off to singing_agent.
    """,
    handoffs=[writer, Sing_ing],  # ✅ Mix of Agent + Handoff object
)

# ---------------------------
# 🚀 Main Runner
# ---------------------------
async def main():
    prompt = input("\nEnter your prompt: ")

    result = await Runner.run(
        starting_agent=triage,
        input=prompt,
        run_config=con
    )

    print("\n📜 Final Output:\n", result.final_output)
    print("🦾 Last agent:", result.last_agent)

if __name__ == "__main__":
    asyncio.run(main())

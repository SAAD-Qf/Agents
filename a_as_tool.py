from agents import (
    Agent,
    set_tracing_disabled,
    RunConfig,
    Runner,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
)
import asyncio
import os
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
# 🧑 Agents
# ---------------------------
Roman = Agent(
    name="Roman_translator",
    instructions="You are a helpful assistant that translates user query from english to roman urdu."
)

Urdu = Agent(
    name="Urdu_translator",
    instructions="You are a helpful assistant that translates user query from english to urdu."
)

# ---------------------------
# 🎯 Orchestrator with tools
# ---------------------------
orchester = Agent(
    name="orchester agent",
    instructions="You are an orchestrator agent that can call other agents to get the job done.",
    tools=[
        Roman.as_tool(
            tool_name="Roman_translator",
            tool_description="Use this tool to translate user query from english to roman urdu."
            ),   
        Urdu.as_tool(
            tool_name="Urdu_translator",
            tool_description="Use this tool to translate user query from english to urdu."
            )     
    ]
)

# ---------------------------
# 🚀 Main Runner
# ---------------------------
async def main():
    result = await Runner.run(orchester, "Please say 'Good morning' in Urdu.", run_config=con)
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())

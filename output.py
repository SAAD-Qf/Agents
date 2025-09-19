from agents import Agent, OpenAIChatCompletionsModel, Runner, RunConfig, AsyncOpenAI, set_tracing_disabled
import os
from dotenv import load_dotenv
from pydantic import BaseModel
import asyncio
from typing import List  # For participants list type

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
    model="nousresearch/deephermes-3-llama-3-8b-preview:free"
)

con = RunConfig(
    model=model,
    tracing_disabled=True
)

# ---------------------------
# 📅 Pydantic model
# ---------------------------
class Calander_Events(BaseModel):
    name: str
    date: str
    participants: List[str]  # Changed to List[str] for compatibility


# ---------------------------
# 🚀 Main function
# ---------------------------
async def main():
    agent = Agent(
        name="Calander Agent",
        instructions="Extract calendar events from text",
        output_type=Calander_Events,
    )

    prompt = input("\nAsk your Query: ")

    # ✅ Fixed Runner usage
    runner = Runner()
    result = await runner.run(
        starting_agent=agent,
        input=prompt,
        run_config=con
    )

    # ✅ Print result
    print("\n📌 Extracted Event:")
    print(result)


# ---------------------------
# 🏁 Run script
# ---------------------------
if __name__ == "__main__":
    asyncio.run(main())

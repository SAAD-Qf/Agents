from dotenv import load_dotenv
import os
from agents import Agent,Runner,OpenAIChatCompletionsModel,set_tracing_disabled,AsyncOpenAI,RunConfig,TResponseInputItem
import asyncio
from agents.run import AgentRunner , set_default_agent_runner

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

# Costum Runnner class and function
class Costum_Run(AgentRunner):
    async def run (self, starting_agent: Agent, input: str | list[TResponseInputItem], **kwargs):
       responce = await super().run (starting_agent, input, **kwargs)
       
       
       return responce

set_default_agent_runner(Costum_Run())


agent = Agent(
    name="my agent",
    instructions="you are a helpful assistant",
    model=model
)


async def main():
    result = await Runner.run(
        starting_agent=agent,
        input="hi",
        run_config=con
    )
    
    print(result.final_output)
    
    
if __name__ == "__main__":
    asyncio.run(main())    
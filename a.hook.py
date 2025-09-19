from agents import (
    Agent,
    set_tracing_disabled,
    RunConfig,
    Runner,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    function_tool,
    ModelSettings,
    enable_verbose_stdout_logging,
    AgentHooks,
    RunContextWrapper,
    TResponseInputItem,
)
import os
import asyncio
import json
from dotenv import load_dotenv
from typing import Any, Optional

# ---------------------------
# 📝 Enable logs
# ---------------------------
# enable_verbose_stdout_logging()

# ---------------------------
# 🌍 Load environment variables
# ---------------------------
load_dotenv()

# ✅ Enable tracing (not disable)
set_tracing_disabled(disabled=False)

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
    tracing_disabled=False  # ✅ allow tracing
)

# ---------------------------
# 🪝 Agent Hooks 
# ---------------------------
class Agent_hook(AgentHooks):
    async def on_llm_end(
        self,
        context: RunContextWrapper,
        agent: Agent,
        response: TResponseInputItem,   
    ) -> None:
        print("🦾 LLM finished response...")
        try:
            print("Response object:", json.dumps(response.dict(), indent=2, default=str))
        except Exception:
            print("Response object (raw):", response)
        
    async def on_llm_start(
        self,
        context: RunContextWrapper,
        agent: Agent,
        system_prompt: Optional[str],
        input_items: list[TResponseInputItem],
    ) -> None:    
        print("✔ llm start on this ...")

    async def on_agent_start(self, context: RunContextWrapper, agent: Agent) -> None: 
        print("👌 agent start here ...")   
        
    async def on_agent_end(
        self,
        context: RunContextWrapper,
        agent: Agent,
        output: Any,
    ) -> None:
        print("🎇 agent is end here ...")  
        
    async def on_handoff(
        self,
        context: RunContextWrapper,
        from_agent: Agent,
        to_agent: Agent,
    ) -> None: 
        print("🎆  on handoff apply here ...") 
        
    async def on_tool_start(
        self,
        context: RunContextWrapper,
        agent: Agent,
        tool: Any,
    ) -> None:  
        print("🔨 on_tool is start here ...")        
        
    async def on_tool_end(
        self,
        context: RunContextWrapper,
        agent: Agent,
        tool: Any,
        result: Any,
    ) -> None:
        print("⚔ on_tool is ends here ...")    
        
        
My_Agent_Hooks = Agent_hook()


agent = Agent(
    name="my agent",
    instructions="you are a helpful assistant",
    model_settings=ModelSettings(temperature=0.9),
    hooks=My_Agent_Hooks
)

async def main():
    run = Runner()
    result = await run.run(
        starting_agent=agent,
        input="Hello, can you process this?",
        run_config=con
    )
    
    print("🎗 Outputs :" , result)    

if __name__ == "__main__":
    asyncio.run(main())    



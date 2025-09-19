from agents import (
    Agent,
    set_tracing_disabled,
    RunConfig,
    Runner,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    function_tool,
    ModelSettings
    
)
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
# ➕ Function tool for addition
# ---------------------------
@function_tool
def add_tool(a: int, b: int) -> int:
    """Return the sum of two numbers"""
    return a + b

# ---------------------------
# 🤖 Addition Agent
# ---------------------------
add_agent = Agent(
    name="Addition Agent",
    instructions="You are an agent that adds multiple numbers.",
    model_settings=ModelSettings(temperature=0.1),  # Lower creativity
    tools=[add_tool],
)

# ---------------------------
# 🌀 Cloned Agent
# ---------------------------
sub_agent = add_agent.clone(
    name="Cloned Agent",
    instructions="You are a creative agent that can also add numbers.",
    model_settings=ModelSettings(temperature=0.9)  # high creativity
)


# ---------------------------
# 🚀 Run the agent
# ---------------------------
result = Runner.run_sync(
    starting_agent=sub_agent,
    input="Add 5 and 10",
    run_config=con
)

print("📜 Final Output:", result.final_output)
print("🦾 Last Agent:", result.last_agent)

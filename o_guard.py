from agents import (
    Agent,
    set_tracing_disabled,
    RunConfig,
    Runner,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    ModelSettings,
    RunContextWrapper,
    output_guardrail,
    GuardrailFunctionOutput,
)
import os
from dotenv import load_dotenv
from pydantic import BaseModel
import asyncio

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
# ✅ Pydantic output schema for Guardrail check
# ---------------------------
class IsCheck(BaseModel):
    is_python: bool
    reason: str

# ---------------------------
# 🛡️ Guardrail agent (for output filtering)
# ---------------------------
output_guardrail_agent = Agent(
    name="Output Guardrail Agent",
    instructions=(
        "You are an agent that checks if the response is related to Python programming or not. "
        "If it is Python-related, respond with is_python=True and give a reason. "
        "If not, respond with is_python=False and give a reason."
    ),
    output_type=IsCheck,
    model=model,
    model_settings=ModelSettings(temperature=0.5),  # medium creativity
)

# ---------------------------
# 🛡️ Output Guardrail function
# ---------------------------
@output_guardrail
async def output_check(ctx: RunContextWrapper, agent: Agent, output: str) -> GuardrailFunctionOutput:
    runner = Runner()
    result = await runner.run(
        starting_agent=output_guardrail_agent,
        input=output,
    )

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_python
    )

# ---------------------------
# 🧑‍💻 Main expert agent with OUTPUT guardrail
# ---------------------------
python_expert_agent = Agent(
    name="Python Expert",
    instructions="You are a Python expert. You only respond to Python-related questions.",
    model=model,
    model_settings=ModelSettings(temperature=0.9),  # higher effectiveness
    output_guardrails=[output_check],  # ✅ FIXED (was input_guardrails)
)

# ---------------------------
# 🚀 Async main function
# ---------------------------
async def main():
    user_input = input("\nAsk your Query: ")

    runner = Runner()
    final_result = await runner.run(
        starting_agent=python_expert_agent,
        input=user_input,
        run_config=con
    )

    print("\n📌 Final Response:")
    print(final_result)

# ---------------------------
# 🏁 Run the script
# ---------------------------
if __name__ == "__main__":
    asyncio.run(main())

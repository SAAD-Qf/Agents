from agents import (
    Agent,
    set_tracing_disabled,
    RunConfig,
    Runner,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    ModelSettings,
    RunContextWrapper,
    input_guardrail,
    output_guardrail,
    TResponseInputItem,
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

key = os.getenv("OPEN_ROUTER_API_KEY")

# ---------------------------
# 🤖 Setup OpenAI client
# ---------------------------
client = AsyncOpenAI(
    api_key=key,
    base_url="https://openrouter.ai/api/v1",
)

model = OpenAIChatCompletionsModel(
    openai_client=client,
    model="nousresearch/deephermes-3-llama-3-8b-preview:free"
)

con = RunConfig(model=model, tracing_disabled=True)

# ---------------------------
# ✅ Pydantic Schemas
# ---------------------------
class MessageCheck(BaseModel):
    is_TypeScript: bool
    check: str

# ---------------------------
# 🛡️ Guardrail Agents
# ---------------------------
input_guardrail_agent = Agent(
    name="Input Guardrail Agent",
    instructions="""You are an agent that checks if the user input is related to TypeScript programming or not. 
    If it is related, respond with is_TypeScript=True and provide a reason. 
    If it is not, respond with is_TypeScript=False and provide a reason.""",
    output_type=MessageCheck,
    model=model,
    model_settings=ModelSettings(temperature=0.5),
)

output_guardrail_agent = Agent(
    name="Output Guardrail Agent",
    instructions="""You are an agent that checks if the response is related to TypeScript programming or not. 
    If it is related, respond with is_TypeScript=True and provide a reason. 
    If it is not, respond with is_TypeScript=False and provide a reason.""",
    output_type=MessageCheck,
    model=model,
    model_settings=ModelSettings(temperature=0.6),
)

# ---------------------------
# 🛡️ Guardrail Functions
# ---------------------------
@input_guardrail
async def input_check(ctx: RunContextWrapper, agent: Agent, input: str | list[TResponseInputItem]) -> GuardrailFunctionOutput:
    runner = Runner()
    result = await runner.run(starting_agent=input_guardrail_agent, input=input)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_TypeScript
    )

@output_guardrail
async def output_check(ctx: RunContextWrapper, agent: Agent, output: str) -> GuardrailFunctionOutput:
    runner = Runner()
    result = await runner.run(starting_agent=output_guardrail_agent, input=output)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_TypeScript
    )

# ---------------------------
# 🧑‍💻 Main Expert Agent
# ---------------------------
TypeScript_expert_agent = Agent(
    name="TypeScript Expert",
    instructions="You are a TypeScript expert. You only respond to TypeScript-related questions.",
    model=model,
    model_settings=ModelSettings(temperature=0.9),
    input_guardrails=[input_check],
    output_guardrails=[output_check],
)

# ---------------------------
# 🚀 Async Main Function
# ---------------------------
async def main():
    user = input("\nAsk Your Question: ")

    runner = Runner()
    final = await runner.run(
        starting_agent=TypeScript_expert_agent,
        input=user,
        run_config=con,
    )

    print("\n📌 Final Response:")
    print(final)

# ---------------------------
# 🏁 Run Script
# ---------------------------
if __name__ == "__main__":
    asyncio.run(main())

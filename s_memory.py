from dotenv import load_dotenv
from agents import Agent,OpenAIChatCompletionsModel,Runner,RunConfig,set_tracing_disabled,SQLiteSession
import os
from openai import AsyncOpenAI

load_dotenv()

set_tracing_disabled(disabled=True)

key = os.getenv("OPEN_ROUTER_API_KEY")

# ---------------------------
# 🤖 Setup OpenAI client
# ---------------------------
# set a session memory instance

memory =SQLiteSession(session_id="agents_coneversations",db_path="test.db") # initilize the database for permanant memory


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

agent = Agent(
    name="my_agent",
    instructions="you are a helpful assistant",
)

result = Runner.run_sync(
    starting_agent=agent,
    input="hi my name is saad ",
    run_config=con,
    session=memory
)
print(result.final_output)


result2 = Runner.run_sync(
    starting_agent=agent,
    input=" do you know my name ?",
    run_config=con,
    session=memory
 )
print(result2.final_output)






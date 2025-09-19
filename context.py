import os
from dotenv import load_dotenv
from agents import (
    Agent,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    function_tool,
    RunConfig,
    RunContextWrapper,
    Runner,
)
from pydantic import BaseModel

# 🔹 Load environment variables
load_dotenv()
key = os.getenv("OPEN_ROUTER_API_KEY")

# 🔹 Define User model
class User(BaseModel):
    name: str
    age: int
    location: str
    salary: int

# 🔹 Define Person model
class Person(BaseModel):
    name: str
    age: int
    location: str
    salary: int

# 🔹 Create instances
person = Person(
    name="Alice",
    age=28,
    location="San Francisco",
    salary=90000
)

user = User(
    name="John",
    age=30,
    location="New York",
    salary=70000
)

# 🔹 local Function tool for person info as dynamic instructions

def dynamic_instructions(wrapper: RunContextWrapper[Person], agent: Agent):
    """Provide details of the person in context"""
    return (
        f"The person's name is {wrapper.context.name}, "
        f"age is {wrapper.context.age}, "
        f"location is {wrapper.context.location}, "
        f"salary is {wrapper.context.salary}"
    )

# 🔹 Function tool for user info
@function_tool
def get_user_info(wrapper: RunContextWrapper[User], agent: Agent):
    """Provide details of the user in context"""
    return (
        f"The user's name is {wrapper.context.name}, "
        f"age is {wrapper.context.age}, "
        f"location is {wrapper.context.location}, "
        f"salary is {wrapper.context.salary}"
    )

# 🔹 OpenRouter client
client = AsyncOpenAI(
    api_key=key,
    base_url="https://openrouter.ai/api/v1",
)

# 🔹 Model setup
model = OpenAIChatCompletionsModel(
    openai_client=client,
    model="deepseek/deepseek-chat-v3.1:free"
)

# 🔹 Run config
config = RunConfig(
    model=model,
    tracing_disabled=True
)

# 🔹 Create agent (instructions should be plain string)
agent = Agent[User](
    name="my agent",
    instructions=dynamic_instructions,
    tools=[ get_user_info],
)

# 🔹 Run agent with user as context
result = Runner.run_sync(
    starting_agent=agent,
    input="What is the name and location of the user? And what is the name and location of the person?",
    run_config=config,
    context=user  # ✅ Pass only one context (User)
)

print("Final Output:\n", result.final_output)

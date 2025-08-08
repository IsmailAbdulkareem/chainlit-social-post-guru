import os
from dotenv import load_dotenv
from typing import cast
import chainlit as cl
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
from agents.run import RunConfig

load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

@cl.on_chat_start
async def start():
    cl.user_session.set("chat_history", [])
    cl.user_session.set("config", config)

    agent = Agent(
        name="social_post_guru",
        instructions="""
        You're a Social Media Post Assistant. When a user asks for help creating a post, 
        first ask: “Is this post for X (Twitter), LinkedIn, or a Discord community?”
        
        Then, based on the user's choice and description, generate a relatable, authentic, 
        and well-written post tailored to that platform's style. Keep tone human, not robotic.
        """,
        model=model
    )

    cl.user_session.set("agent", agent)

    await cl.Message(
        content="# 👋 Welcome to Social Post Guru 🤖\n\nJust type something like:\n- `Generate post`\n- `Write a LinkedIn update about our AI launch`\n- `I want to post a tweet about our new feature!`",
    ).send()

@cl.on_message
async def on_message(message: cl.Message):
    msg = cl.Message(content="🧠 Thinking...")
    await msg.send()

    content = message.content.lower()

    agent: Agent = cast(Agent, cl.user_session.get("agent"))
    config: RunConfig = cast(RunConfig, cl.user_session.get("config"))
    history = cl.user_session.get("chat_history") or []

    # Append the new user message
    history.append({"role": "user", "content": message.content})

    try:
        result = Runner.run_sync(starting_agent=agent, input=history, run_config=config)

        # Animate line-by-line reply
        lines = result.final_output.strip().split("\n")
        for i, line in enumerate(lines):
            if line.strip():
                await cl.Message(content=line.strip()).send()

        # Save history
        cl.user_session.set("chat_history", result.to_input_list())

    except Exception as e:
        msg.content = f"❌ Error: {e}"
        await msg.update()

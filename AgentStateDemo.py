import asyncio
import os
from dataclasses import dataclass

from agentscope.agent import Agent
from agentscope.state import AgentState
from agentscope.model import OpenAIChatModel
from agentscope.credential import OpenAICredential
from agentscope.message import UserMsg
from agentscope.app.storage import RedisStorage, SessionConfig
from dotenv import load_dotenv

USER_ID = "user_123"
AGENT_ID = "agent_456"
SESSION_ID = "session_789"

load_dotenv()
@dataclass
class Settings:
    redis_host: str
    redis_port: int
    redis_password: str | None
    api_key: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            redis_host=os.getenv("REDIS_HOST", "localhost"),
            redis_port=int(os.getenv("REDIS_PORT", "6379")),
            redis_password=os.getenv("REDIS_PASSWORD"),
            api_key=os.getenv("API_KEY"),
        )


settings = Settings.from_env()
print("Loaded settings:", settings)

async def main():
    llm = OpenAIChatModel(
        model="deepseek-ai/DeepSeek-V4-Flash",
        credential=OpenAICredential(
            api_key=settings.api_key,
            base_url="https://api.siliconflow.cn/v1",
        ),
    )
    async with RedisStorage(
        host=settings.redis_host,
        port=settings.redis_port,
        password=settings.redis_password,
    ) as storage:
        # 从存储中加载状态，若不存在则使用全新状态
        record = await storage.get_session(
            user_id=USER_ID,
            agent_id=AGENT_ID,
            session_id=SESSION_ID,
        )
        state = record.state if record else AgentState()

        # 使用恢复的状态创建智能体
        agent = Agent(
            name="my_agent",
            system_prompt="你是一个有帮助的助手。",
            model=llm,
            state=state,
        )

        # 执行一轮 reply
        result = await agent.reply(
            UserMsg(name="user", content="拙劣的模仿"),
        )
        print(result.get_text_content())

        # 首次运行先创建 session，后续运行再只更新 state
        if record is None:
            await storage.upsert_session(
                user_id=USER_ID,
                agent_id=AGENT_ID,
                session_id=SESSION_ID,
                config=SessionConfig(workspace_id="default"),
                state=agent.state,
            )
        else:
            await storage.update_session_state(
                user_id=USER_ID,
                agent_id=AGENT_ID,
                session_id=SESSION_ID,
                state=agent.state,
            )

asyncio.run(main())

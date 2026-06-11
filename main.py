
import asyncio
import os

from agentscope.agent import Agent
from agentscope.credential import OpenAICredential
from agentscope.event import EventType, ReplyEndEvent, ReplyStartEvent, TextBlockDeltaEvent, ToolCallStartEvent, ToolResultEndEvent
from agentscope.message import AssistantMsg, UserMsg
from agentscope.model import OpenAIChatModel
from agentscope.tool import Bash, Edit, Read, Read, Toolkit, Write
from dotenv import load_dotenv

load_dotenv()
llm = OpenAIChatModel(
    model = "deepseek-ai/DeepSeek-V4-Flash",
    credential=OpenAICredential(api_key = os.getenv("API_KEY"), base_url = "https://api.siliconflow.cn/v1"),
)
async def main() -> None:
    agent = Agent(
        name = "Jarvis",
        system_prompt = "你叫Jarvis，是我的人工智能助手，协助我完成各种任务。",
        model = llm,
        toolkit=Toolkit(tools = [Bash(), Read(), Write(), Edit()]),
    )
    user_msg = UserMsg(name="Shawn", content="请帮我写一个Python函数，计算两个数的和。")
    async for event in agent.reply_stream(user_msg):
        if isinstance(event, ReplyStartEvent):
            msg = AssistantMsg(name=event.name, content=[], id=event.reply_id)
        elif isinstance(event, TextBlockDeltaEvent):
            print(event.delta, end="", flush=True)
        elif isinstance(event, ToolCallStartEvent):
            print(f"\n[正在调用 {event.tool_call_name}...]")
        elif isinstance(event, ToolResultEndEvent):
            print(f"[工具执行完成：{event.state}]")
        elif isinstance(event, ReplyEndEvent):
            print("\n[完成]")
        # 始终将事件追加到消息中
        if msg is not None:
            msg.append_event(event)
    print("\n完整消息内容：", msg)
asyncio.run(main())
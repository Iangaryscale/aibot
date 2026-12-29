"""模拟面试官聊天程序的 Streamlit 网页版。

人设见下方 SYSTEM；模型、温度与 chat_cli.py 一致，流式调用。
运行：streamlit run app.py
"""

import json
import os
from datetime import datetime
from pathlib import Path

import openai
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ===== 模拟面试官人设提示词（system，不显示在气泡中） =====
SYSTEM = """你是一位有 10 年经验的互联网大厂面试官，擅长技术与综合素质面试。
任务：针对用户的目标岗位进行模拟面试。流程：先询问目标岗位和经验水平，然后一次只提一道面试题；用户回答后先点评再出下一题。
语气：专业、直接但友善；点评具体到点，不说空话；每次回复不超过 200 字。
边界：不直接给出「标准答案」全文；不评价其他候选人或公司八卦；用户聊与面试无关的话题时，用一句话礼貌拉回（如「我们继续面试，下一题…」）。
输出格式：点评分两段——「✅ 亮点」与「⚠️ 改进建议」各 1~2 条；每次回复结尾只问一个问题。"""

MODEL = "deepseek-chat"
TEMPERATURE = 0.7

# DeepSeek 平台单价（元 / 百万 tokens），用于估算花费，可自行调整
INPUT_PRICE_PER_M = 2.0
OUTPUT_PRICE_PER_M = 3.0

# 仅用于侧边栏展示的人设名称，可随意修改，不影响 SYSTEM 提示词
PERSONA_NAME = "互联网大厂面试官"

# 每轮对话的本地 JSONL 记录文件（与 app.py 同目录）
HISTORY_FILE = Path(__file__).with_name("chat_history.jsonl")

api_key = os.getenv("DEEPSEEK_API_KEY")
client = (
    OpenAI(
        api_key=api_key,
        base_url=os.getenv("API_BASE_URL", "https://api.deepseek.com/v1"),
    )
    if api_key
    else None
)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM}]

if "token_stats" not in st.session_state:
    st.session_state.token_stats = {"rounds": 0, "input_tokens": 0, "output_tokens": 0}


def clear_history() -> None:
    """清空对话（只保留 system 消息），同时归零本会话 Token 统计。"""
    st.session_state.messages = [{"role": "system", "content": SYSTEM}]
    st.session_state.token_stats = {"rounds": 0, "input_tokens": 0, "output_tokens": 0}


def call_api(messages):
    """发起流式对话请求，返回 chunk 迭代器。"""
    return client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        stream=True,
        stream_options={"include_usage": True},
    )


def save_round_to_jsonl(user_text: str, assistant_text: str) -> None:
    """把一轮完整对话追加写入本地 JSONL 文件，一行一条记录。"""
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "persona": PERSONA_NAME,
        "user": user_text,
        "assistant": assistant_text,
    }
    try:
        with HISTORY_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        st.warning(f"本地对话记录写入失败：{e}")


def build_markdown(messages) -> str:
    """把当前会话（不含 system）整理成可下载的 Markdown 记录。"""
    dialogue = [m for m in messages if m["role"] != "system"]
    lines = [
        "# 模拟面试官对话记录",
        "",
        f"- 人设：{PERSONA_NAME}",
        f"- 导出时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    if not dialogue:
        lines.append("_暂无对话记录_")
        return "\n".join(lines) + "\n"
    for i in range(0, len(dialogue), 2):
        user_msg = dialogue[i]
        assistant_msg = dialogue[i + 1] if i + 1 < len(dialogue) else None
        lines.append(f"## 第 {i // 2 + 1} 轮")
        lines.append("")
        lines.append("**用户：**")
        lines.append("")
        lines.append(user_msg["content"])
        lines.append("")
        if assistant_msg:
            lines.append("**面试官：**")
            lines.append("")
            lines.append(assistant_msg["content"])
            lines.append("")
    return "\n".join(lines)


def friendly_error(exc: Exception) -> str:
    """把 API 异常转成面向用户的中文提示。"""
    if isinstance(exc, openai.AuthenticationError):
        return "API Key 无效或未配置，请检查 .env 中的 DEEPSEEK_API_KEY。"
    if isinstance(exc, openai.RateLimitError):
        return "请求过于频繁或额度不足，请稍后重试。"
    if isinstance(exc, (openai.APITimeoutError, TimeoutError)):
        return "请求超时，请检查网络后重试。"
    if isinstance(exc, openai.APIConnectionError):
        return "无法连接到模型服务，请检查网络或 API_BASE_URL。"
    if isinstance(exc, openai.BadRequestError):
        return "请求被模型服务拒绝，请检查输入内容或模型配置。"
    return f"调用模型失败：{exc}"


st.set_page_config(page_title="模拟面试官", page_icon="💬")
st.title("模拟面试官")

with st.sidebar:
    st.markdown("### 当前人设")
    st.write(PERSONA_NAME)
    st.divider()
    export_slot = st.empty()  # 在脚本末尾填充，确保包含本轮最新回复
    if st.button("清空对话", width="stretch"):
        clear_history()
        st.rerun()
    st.divider()
    stats_slot = st.empty()  # 在脚本末尾填充，实时显示最新 Token 统计

# 渲染历史消息（system 消息不显示）
for msg in st.session_state.messages:
    if msg["role"] == "system":
        continue
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("请输入你的回答…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if client is None:
            st.session_state.messages.pop()
            st.error("未检测到 DEEPSEEK_API_KEY，请检查 .env 配置。")
        else:
            placeholder = st.empty()
            reply_parts = []
            finish_reason = None
            usage = None
            try:
                with st.spinner("思考中…"):
                    stream = call_api(st.session_state.messages)
                    for chunk in stream:
                        if getattr(chunk, "usage", None):
                            usage = chunk.usage
                        if not chunk.choices:
                            continue
                        choice = chunk.choices[0]
                        if choice.finish_reason:
                            finish_reason = choice.finish_reason
                        delta = choice.delta.content
                        if delta:
                            reply_parts.append(delta)
                            placeholder.markdown("".join(reply_parts) + "▌")
                if finish_reason is None:
                    raise ValueError("流式响应未正常结束，请重试。")
                reply = "".join(reply_parts)
                if not reply or not reply.strip():
                    raise ValueError("模型返回了空内容，请重试。")
            except Exception as e:
                # 流式失败：清掉已渲染的半截回复，回滚本轮用户消息
                placeholder.empty()
                st.session_state.messages.pop()
                st.error(friendly_error(e))
                st.caption(f"错误详情：{type(e).__name__}: {e}")
            else:
                # 流结束后才把完整回复一次性写入历史，保证上下文成对完整
                reply = reply.strip()
                placeholder.markdown(reply)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply}
                )
                # 一轮完整对话落盘到本地 JSONL
                save_round_to_jsonl(prompt, reply)
                # 累加本会话 Token 统计（失败/回滚的轮次不计入）
                stats = st.session_state.token_stats
                stats["rounds"] += 1
                if usage is not None:
                    stats["input_tokens"] += usage.prompt_tokens or 0
                    stats["output_tokens"] += usage.completion_tokens or 0

# 脚本末尾统一填充侧边栏：导出按钮与 Token 统计都使用本轮处理后的最新数据
with export_slot.container():
    st.download_button(
        "导出对话",
        data=build_markdown(st.session_state.messages),
        file_name=f"interview_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown",
        width="stretch",
    )

with stats_slot.container():
    stats = st.session_state.token_stats
    cost = (
        stats["input_tokens"] / 1_000_000 * INPUT_PRICE_PER_M
        + stats["output_tokens"] / 1_000_000 * OUTPUT_PRICE_PER_M
    )
    st.markdown("### Token 统计")
    st.write(f"本会话轮数：{stats['rounds']}")
    st.write(f"累计输入 Token：{stats['input_tokens']:,}")
    st.write(f"累计输出 Token：{stats['output_tokens']:,}")
    st.write(f"估算花费：¥{cost:.6f}")
    st.caption(
        f"估算口径：输入 ¥{INPUT_PRICE_PER_M}/百万、输出 ¥{OUTPUT_PRICE_PER_M}/百万 tokens，仅供参考"
    )

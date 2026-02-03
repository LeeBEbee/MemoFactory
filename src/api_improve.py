from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import JSONResponse, StreamingResponse
import json
from engine import llm_engine
from config import settings
import os
import asyncio
import time
import uuid
from typing import Any, Dict, Generator, List, Optional

router = APIRouter()
if not os.path.exists(settings.HISTORY_DIR):
    os.makedirs(settings.HISTORY_DIR)

END_TOKEN = "<|END|>"  # 你现有 ws 约定的结束符 :contentReference[oaicite:1]{index=1}

# -------------------------
# History helpers (unchanged)
# -------------------------
def get_history_file_path(user_id, chat_id):
    return os.path.join(settings.HISTORY_DIR, f"{user_id}_{chat_id}.json")

def load_history(user_id, chat_id):
    file_path = get_history_file_path(user_id, chat_id)
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_history(user_id, chat_id, messages):
    file_path = get_history_file_path(user_id, chat_id)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

def ensure_system_prompt(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """注入/更新 system prompt，保持与你现有 ws 行为一致 :contentReference[oaicite:2]{index=2}"""
    if settings.SYSTEM_PROMPT:
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = settings.SYSTEM_PROMPT
        else:
            messages.insert(0, {"role": "system", "content": settings.SYSTEM_PROMPT})
    return messages

def sse_event(data: str) -> bytes:
    return f"data: {data}\n\n".encode("utf-8")

def make_chatcmpl_chunk(
    chunk_id: str,
    model: str,
    content: Optional[str] = None,
    finish_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """
    OpenAI chat.completion.chunk 最小兼容结构：
    openai.py 只要能从 choices[0].delta.content 读到流式文本即可。
    """
    delta: Dict[str, Any] = {}
    if content is not None:
        delta["content"] = content

    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }

# -------------------------
# 1) Your existing websocket endpoint (unchanged)
# -------------------------
@router.websocket("/chat/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("已连接成功(WebSocket)")
    try:
        while True:
            data = await websocket.receive_json()
            prompt = data.get("prompt")
            user_id = data.get("user_id", "default_user")
            chat_id = data.get("chat_id", "default_chat")
            max_tokens = data.get("max_tokens", settings.DEFAULT_MAX_TOKENS)
            temperature = data.get("temperature", settings.DEFAULT_TEMPERATURE)
            enable_thinking = data.get("enable_thinking", settings.ENABLE_THINKING)

            messages = load_history(user_id, chat_id)
            messages = ensure_system_prompt(messages)
            messages.append({"role": "user", "content": prompt})

            print(f"收到指令[{user_id}|{chat_id}]: {prompt}  思考模式:{enable_thinking} 提示词已注入")

            full_response = ""
            for chunk in llm_engine.stream_chat(messages, max_tokens, temperature, enable_thinking=enable_thinking):
                await websocket.send_text(chunk)
                full_response += chunk
                await asyncio.sleep(0)

            messages.append({"role": "assistant", "content": full_response})
            save_history(user_id, chat_id, messages)

            await websocket.send_text(END_TOKEN)

    except WebSocketDisconnect:
        print("对方挂断了电话")
    except json.JSONDecodeError:
        print("接受到非法JSON数据")
    except Exception as e:
        print(f"发生错误：{e}")
        await websocket.close()

# -------------------------
# 2) NEW: OpenAI-compatible endpoint
#    POST /v1/chat/completions
# -------------------------
@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    兼容 openai.py 的 OpenAI ChatCompletions 调用方式。
    支持：
      - stream: true  -> SSE (data: {...}\n\n ... data: [DONE]\n\n)
      - stream: false -> 一次性 JSON 返回
    """
    body = await request.json()

    model = body.get("model", "local-model")
    messages_in = body.get("messages", [])
    stream = bool(body.get("stream", True))

    # openai.py 可能会传这些参数（你在 openai.py 里也做了处理）:contentReference[oaicite:3]{index=3}
    max_tokens = body.get("max_tokens", settings.DEFAULT_MAX_TOKENS)
    temperature = body.get("temperature", settings.DEFAULT_TEMPERATURE)

    # 兼容你现有 thinking 开关（如果 client 不传，就用默认）:contentReference[oaicite:4]{index=4}
    enable_thinking = body.get("enable_thinking", settings.ENABLE_THINKING)

    # 用于 history：如果 client 不传 session/user 信息，就落到 default
    # 你也可以按需改成从 headers/cookies 获取
    user_id = body.get("user_id", "default_user")
    chat_id = body.get("chat_id", "default_chat")

    # 组装 messages：优先使用客户端 messages（OpenAI 标准），同时注入 system prompt
    # 注：如果你希望完全由服务端维护多轮历史，就改为先 load_history 再 append messages_in
    messages: List[Dict[str, Any]] = []
    # 这里选择“客户端 messages 为准”的策略，最贴近 openai.py 语义
    for m in messages_in:
        role = m.get("role", "user")
        content = m.get("content", "")
        messages.append({"role": role, "content": content})
    messages = ensure_system_prompt(messages)

    if stream:
        def gen() -> Generator[bytes, None, None]:
            chunk_id = f"chatcmpl-{uuid.uuid4().hex}"

            # 可选：先发一个空 chunk，提升部分客户端兼容性
            yield sse_event(json.dumps(make_chatcmpl_chunk(chunk_id, model, content=""), ensure_ascii=False))

            full_response = ""
            for piece in llm_engine.stream_chat(messages, max_tokens, temperature, enable_thinking=enable_thinking):
                full_response += piece
                payload = make_chatcmpl_chunk(chunk_id, model, content=piece)
                yield sse_event(json.dumps(payload, ensure_ascii=False))

            # 保存历史：把这轮 user/assistant 存下来（按你现有历史格式）:contentReference[oaicite:5]{index=5}
            #新增，保存预填充内容
            prefilled_content=llm_engine.consume_prefilled_text()
            hist = load_history(user_id, chat_id)
            hist = ensure_system_prompt(hist)
            # 仅追加本轮最后一条 user + assistant（避免重复把整个 messages_in 存进去）
            last_user = None
            for m in reversed(messages_in):
                if m.get("role") == "user":
                    last_user = m.get("content", "")
                    break
            if last_user is not None:
                hist.append({"role": "user", "content": last_user})
            hist.append({"role": "assistant", "content": full_response})
            save_history(user_id, chat_id, hist)

            # 结束
            end_payload = make_chatcmpl_chunk(chunk_id, model, content=None, finish_reason="stop")
            yield sse_event(json.dumps(end_payload, ensure_ascii=False))
            yield sse_event("[DONE]")

        return StreamingResponse(gen(), media_type="text/event-stream")

    # non-stream: 一次性生成
    full_response = ""
    for piece in llm_engine.stream_chat(messages, max_tokens, temperature, enable_thinking=enable_thinking):
        full_response += piece

    # 保存历史
    hist = load_history(user_id, chat_id)
    hist = ensure_system_prompt(hist)
    last_user = None
    for m in reversed(messages_in):
        if m.get("role") == "user":
            last_user = m.get("content", "")
            break
    if last_user is not None:
        hist.append({"role": "user", "content": last_user})
    hist.append({"role": "assistant", "content": full_response})
    save_history(user_id, chat_id, hist)

    resp = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": full_response},
                "finish_reason": "stop",
            }
        ],
    }
    return JSONResponse(resp)


# -------------------------
# 3) NEW
# -------------------------

#3.1 Load History 
#提前将历史记录计算，放在kvcache中
#清空显存 -> 读取磁盘历史 -> 灌入显存
@router.post("/v1/chat/load_history")
async def api_load_history(request:Request):
    try:
        body = await request.json()
        user_id = body.get("user_id", "default_user")
        chat_id = body.get("chat_id", "default_chat")

        llm_engine.reset_session()#重置引擎状态

        #读取文件
        hist_messages = load_history(user_id,chat_id)
        hist_messages = ensure_system_prompt(hist_messages)

        #预热历史记录到缓存（如果有）
        if hist_messages:
            llm_engine.prefill_history(hist_messages)
        
        return JSONResponse({
            "status": "success",
            "message": f"History loaded. ({len(hist_messages)} msgs)"
        })
    except Exception as e:
        return JSONResponse({"error":str(e)},status_code=500)

#3.2 Prefill Prepare
#将语句片段先塞入显存，进行计算，实现人边说话，机器边推理
@router.post("/v1/chat/prefill_prepare")
async def api_prefill_prepare(request:Request):
    try:
        body = await request.json()
        content = body.get("content","")

        if content:
            llm_engine.prefill_current_user_stream(content)
            return JSONResponse({"status": "success", "len": len(content)})
        else:
            return JSONResponse({"error": "Empty content"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

#3.3 Chat Continue
#将预填充的内容输入大模型进行推理
# 这部分根据chat_completions改编而来，应该可以适配
@router.post("/v1/chat/continue")
async def api_chat_continue(request: Request):
    body = await request.json()

    # 参数提取
    model = body.get("model", "local-model")
    user_id = body.get("user_id", "default_user")
    chat_id = body.get("chat_id", "default_chat")
    max_tokens = body.get("max_tokens", settings.DEFAULT_MAX_TOKENS)
    temperature = body.get("temperature", settings.DEFAULT_TEMPERATURE)
    enable_thinking = body.get("enable_thinking", settings.ENABLE_THINKING)

    stream = True

    def gen() -> Generator[bytes, None, None]:
        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        yield sse_event(json.dumps(make_chatcmpl_chunk(chunk_id, model, content=""), ensure_ascii=False))

        full_response = ""
        for piece in llm_engine.stream_chat_continue(max_tokens,temperature,enable_thinking):
            full_response +=piece
            payload = make_chatcmpl_chunk(chunk_id,model,content=piece)
            yield sse_event(json.dumps(payload,ensure_ascii=False))
        
        #存档逻辑
        user_input_content=llm_engine.consume_prefilled_text()

        if user_input_content or full_response:
            hist=load_history(user_id,chat_id)
            hist=ensure_system_prompt(hist)
            if user_input_content:
                hist.append({"role":"user","content":user_input_content})
            hist.append({"role": "assistant", "content": full_response})
            save_history(user_id,chat_id,hist)
            
        end_payload = make_chatcmpl_chunk(chunk_id, model, content=None, finish_reason="stop")
        yield sse_event(json.dumps(end_payload, ensure_ascii=False))
        yield sse_event("[DONE]")

    #清空当前对话缓存
    # llm_engine.reset_session()
    return StreamingResponse(gen(), media_type="text/event-stream")



from fastapi import APIRouter,WebSocket,WebSocketDisconnect
import json
from engine import llm_engine
from config import settings
import os
import asyncio

router = APIRouter()
if not os.path.exists(settings.HISTORY_DIR):
        os.makedirs(settings.HISTORY_DIR)

def get_history_file_path(user_id,chat_id):
        return os.path.join(settings.HISTORY_DIR,f"{user_id}_{chat_id}.json")

#加载历史记录，文件不存在则返回空列表
def load_history(user_id,chat_id):
        file_path=get_history_file_path(user_id,chat_id)
        if os.path.exists(file_path):
                try:
                        with open(file_path,"r",encoding="utf-8") as f:
                                return json.load(f)
                except Exception:
                        return []
        return []

def save_history(user_id,chat_id,messages):
        file_path=get_history_file_path(user_id,chat_id)
        with open(file_path,"w",encoding="utf-8") as f:
                json.dump(messages,f,ensure_ascii=False,indent=2)

@router.websocket("/chat/stream")
async def websocket_endpoint(websocket:WebSocket):
        #建立连接
        await websocket.accept()
        print("已连接成功(WebSocket)")
        try:
                while True:#保持通话等待在线指令
                        data= await websocket.receive_json()
                        prompt=data.get("prompt")
                        user_id = data.get("user_id","default_user")
                        chat_id = data.get("chat_id","default_chat")
                        max_tokens=data.get("max_tokens",settings.DEFAULT_MAX_TOKENS)
                        temperature=data.get("temperature",settings.DEFAULT_TEMPERATURE)
                        enable_thinking = data.get("enable_thinking",settings.ENABLE_THINKING)

                        #加载历史
                        messages= load_history(user_id,chat_id)
                        
                        if settings.SYSTEM_PROMPT:
                                if messages and messages[0]["role"] == "system":
                                        messages[0]["content"]=settings.SYSTEM_PROMPT
                                else:
                                        messages.insert(0,{"role":"system","content":settings.SYSTEM_PROMPT})

                        messages.append({"role":"user","content":prompt})

                        print(f"收到指令[{user_id}|{chat_id}]:{prompt}  思考模式:{enable_thinking} 提示词已注入")

                        full_response=""
                        #实时发送，每收到一个指令立刻发出去
                        for chunk in llm_engine.stream_chat(messages,max_tokens,temperature,enable_thinking=enable_thinking):
                                await websocket.send_text(chunk)
                                full_response+=chunk
                                await asyncio.sleep(0)

                        messages.append({"role":"assistant","content":full_response})
                        save_history(user_id,chat_id,messages)

                        #发送这段话说完了，此时约定的结束符为<|END|>
                        await websocket.send_text("<|END|>")

        except WebSocketDisconnect:
                print("对方挂断了电话")
        except json.JSONDecodeError:
                print("接受到非法JSON数据")
        except Exception as e:
                print(f"发生错误：{e}")
                await websocket.close()
        
                                        
                                
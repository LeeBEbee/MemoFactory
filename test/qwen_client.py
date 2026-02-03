#客户端SDK
import time  
import json
import uuid
from websocket import create_connection

class QwenClient:
    def __init__(self,host="127.0.0.1",port=8000):
        self.uri = f"ws://{host}:{port}/chat/stream"
    def chat(self,prompt:str,user_id:str = "default_user",chat_id:str=None,
             max_tokens: int=512,temperature:float = 0.7,enable_thinking:bool = False):
        if chat_id is None:
            chat_id = str(uuid.uuid4())
        try:
            #建立同步连接
            ws=create_connection(self.uri)

            playload = {
                "prompt":prompt,
                "user_id":user_id,
                "chat_id":chat_id,
                "max_tokens":max_tokens,
                "temperature":temperature,
                "enable_thinking":enable_thinking
            }
            ws.send(json.dumps(playload))

            while True:
                result = ws.recv()
                if result == "<|END|>":
                    break
                yield result
            ws.close()
        except Exception as e:
            yield f"[连接错误]:{str(e)}"


if __name__ == "__main__":
    client = QwenClient()
    uid,cid = "test_user_2","test_chat_2"
    print("对话测试")
    while True:
        prompt=input("\nUser:")
        print("Bot:")
        t0=time.time()
        first=True
        for chunk in client.chat(prompt,user_id=uid,chat_id=cid,enable_thinking=True):
            if first:
                print(f"[TTFT:{time.time()-t0:.3f}s]",end="")
                first=False
            print(chunk,end="",flush=True)
        print(f"[EndTime:{time.time()-t0:.3f}s]",end="")
        print("")

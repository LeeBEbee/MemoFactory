import sys
import os

current_dir=os.path.dirname(os.path.abspath(__file__))
parent_dir=os.path.dirname(current_dir)
sys.path.append(parent_dir)
sys.path.append(os.path.join(parent_dir,"src"))

from fastapi.testclient import TestClient
from src.api import router
from fastapi import FastAPI

#搭建测试环境
app=FastAPI()
app.include_router(router)
client=TestClient(app)

def test_websocket():
    print("开始测试WebSocket流式接口")

    payload={
        "prompt":"这里好黑，我好想回家，妈妈，呜呜呜",
        "max_tokens":512,
        "temperature":0.7
    }
    #建立websocket连接
    with client.websocket_connect("/chat/stream") as websocket:
        print("连接成功，发送指令...")

        #发送json数据
        websocket.send_json(payload)
        print("准备接收数据：")

        while True:
            chunk=websocket.receive_text()
            #检查到结束标志
            if chunk == "<|END|>":
                break
            #流式打印
            print(chunk,end="",flush=True)

        print("\n 测试结束")
if __name__ == "__main__":
    test_websocket()
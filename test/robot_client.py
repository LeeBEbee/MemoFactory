import asyncio
import websockets
import json
#机器人连接服务器的测试代码

SERVER_URL="ws://localhost:8000/chat/stream"

async def chat():
    print(f"正在尝试连接大模型：{SERVER_URL}...")
    try:
        #建立连接
        async with websockets.connect(
            SERVER_URL,
            ping_interval=None,
            ping_timeout=None
            ) as websocket:
            print("服务器模型连接成功")
            while True:
                #模拟收到的消息
                user_input=input("User：")
                if user_input.lower() in ["exit","quit","q"]:
                    print("正在关闭连接...")
                    break

                #将消息打包发送
                payload={
                    "prompt":user_input,
                    "max_tokens":512,
                    "temperature":0.7
                }
                await websocket.send(json.dumps(payload))
                print("Rebort：",end="")

                #实时接受流式回复
                while True:
                    response = await websocket.recv()#此时接受到的是一个chunk
                    #判断是否结束
                    if response == "<|END|>":
                        break
                    print(response,end="",flush=True)
                print("",end="\n")
    except ConnectionRefusedError:
        print("连接失败，请确认服务器启动状态")
    except Exception as e:
        print(f"发生错误：{e}")

if __name__ == "__main__":
    asyncio.run(chat())






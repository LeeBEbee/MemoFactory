import uvicorn
from fastapi import FastAPI
from config import settings
# from api import router #在api.py中定义的websocket路由
from api_improve import router
#用户端的使用方法请见 test/robot_client.py
#初始化app
app=FastAPI(
    title="Child Robot Backend",
    version="1.0.0",
    description=f"基于{settings.MODEL_PATH}"
)

#挂载路由，把api.py的功能连到主程序上
app.include_router(router)

#根路径心跳检测
@app.get("/")
def health_check():
    return{"status":"online","model":settings.MODEL_PATH}

#启动逻辑
if __name__ == "__main__":
    print(f"服务器正在启动... 监听窗口：{settings.PORT}")
    #启动 uvicorn 服务器
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False,
        #保证及时卡住一会，连接也不会终止
        ws_ping_interval=None,
        ws_ping_timeout=None
    )



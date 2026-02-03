import time
import json
import requests
import uuid

class NewAPIClient:
    def __init__(self, host="127.0.0.1", port=8000):
        self.base_url = f"http://{host}:{port}"
        self.history_url = f"{self.base_url}/v1/chat/load_history"
        self.prefill_url = f"{self.base_url}/v1/chat/prefill_prepare"
        self.continue_url = f"{self.base_url}/v1/chat/continue"

    # 初始化：加载历史记录 & 重置 KV Cache
    def init_context(self, user_id: str, chat_id: str):
        try:
            payload = {"user_id": user_id, "chat_id": chat_id}
            resp = requests.post(self.history_url, json=payload)
            if resp.status_code == 200:
                print(f"[Init] {resp.json().get('message')}")
            else:
                print(f"[Init Error] {resp.text}")
        except Exception as e:
            print(f"[Init Exception] {e}")

    # 预填充：发送语音识别出的文字片段
    def prefill_chunk(self, content: str):
        try:
            requests.post(self.prefill_url, json={"content": content})
        except Exception as e:
            print(f"[Prefill Error] {e}")

    # 生成：触发模型推理并接收流式响应
    def generate_stream(self, user_id: str, chat_id: str, max_tokens=512, temperature=0.7, enable_thinking=False):
        payload = {
            "model": "local-model",
            # 这里不需要发 messages，因为都在 KV Cache 里了
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": enable_thinking,
            "user_id": user_id,
            "chat_id": chat_id
        }
        
        try:
            with requests.post(self.continue_url, json=payload, stream=True) as response:
                if response.status_code != 200:
                    yield f"[Error: {response.status_code}] {response.text}"
                    return
                
                for line in response.iter_lines():
                    if not line: continue
                    decoded_line = line.decode('utf-8')
                    if decoded_line.startswith("data: "):
                        data_str = decoded_line[6:]
                        if data_str.strip() == "[DONE]": break
                        try:
                            data_json = json.loads(data_str)
                            choices = data_json.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    yield content
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            yield f"[Conn Error] {str(e)}"

if __name__ == "__main__":
    client = NewAPIClient()
    
    # 设定测试用户
    uid = "test_user_voice2"
    cid = "test_chat_voice2"
    
    print("\n=== 测试场景: ASR流式输入 + 极速响应 ===")
    
    #  初始化 (加载历史)
    client.init_context(uid, cid)
    
    # 模拟 ASR (语音转文字) 逐字蹦出
    # 假设用户说："请问，杭州，有什么，好吃的？"
    asr_stream = ["请问，", "杭州", "有什么", "好吃的", "推荐吗？"]
    
    print("User(ASR): ", end="", flush=True)
    for chunk in asr_stream:
        # 模拟说话过程中的预填充
        client.prefill_chunk(chunk) 
        print(f"{chunk}", end="...", flush=True)
        time.sleep(0.3) # 模拟说话停顿，这段时间 GPU 已经在做计算了！
    
    print("\n[说话结束，立即触发生成]")
    
    # 触发生成 (此时 KV Cache 已经包含上述所有内容)
    print("Bot: ", end="")
    t0 = time.time()
    first_token_flag = True
    
    for chunk in client.generate_stream(uid, cid, enable_thinking=False):
        if first_token_flag:
            latency = time.time() - t0
            print(f"[TTFT: {latency*1000:.1f}ms] ", end="") 
            first_token_flag = False
        print(chunk, end="", flush=True)
    
    print(f"\n[Total Time: {time.time()-t0:.2f}s]")


    print("\n=== 进入多轮对话手动模式 (输入 'exit' 退出) ===")
    
    while True:
        try:
            text = input("\nUser: ")
            if not text or text == "exit": break
        except EOFError:
            break
            
        # 手动模式下，直接把整句扔进去预填充 (模拟说完话的一瞬间)
        client.prefill_chunk(text)
        print("Bot: ", end="")
        t0 = time.time()
        first_token_flag = True
        
        for chunk in client.generate_stream(uid, cid, enable_thinking=False):
            if first_token_flag:
                # 计算首字延迟
                print(f"[TTFT: {(time.time()-t0)*1000:.1f}ms] ", end="")
                first_token_flag = False
            print(chunk, end="", flush=True)
            
        print(f"\n[Total Time: {time.time()-t0:.2f}s]")
   
import time
import json
import requests
import uuid

class OpenAIClient:
    def __init__(self,host="127.0.0.1",port=8000):
      self.url=f"http://{host}:{port}/v1/chat/completions"
      self.prefill_url=f"http://{host}:{port}/v1/chat/prefill"
    
    #历史消息+实时对话预填充
    def prefill(self,text_segment:str,user_id:str = "default_user",chat_id: str = None):
        try:
            payload={
                "content":text_segment,
                "user_id":user_id,
                "chat_id":chat_id
                }
            requests.post(self.prefill_url,json=payload)
        except Exception as e:
            print(f"[预填充错误]:{e}")
    

    def chat(self,prompt:str,user_id:str="default_user",chat_id:str=None,max_tokens:int = 512,temperature:float=0.7,enable_thinking:bool=False):
        if chat_id is None:
          chat_id = str(uuid.uuid4())
        messages=[{"role":"user","content":prompt}]
        payload={
           "model":"local-model",
           "messages":messages,
           "stream":True,
           "max_tokens":max_tokens,
           "temperature":temperature,
           "enable_thinking":enable_thinking,
           "user_id":user_id,
           "chat_id":chat_id
        }
        try:
           with requests.post(self.url,json=payload,stream=True) as response:
                if response.status_code !=200:
                    yield f"[错误:HTTP{response.status_code}]{response.text}"
                    return
                for line in response.iter_lines():
                    if not line:
                        continue
                    decoded_line=line.decode('utf-8')
                    if decoded_line.startswith("data: "):
                        data_str = decoded_line[6:]
                        if data_str.strip() == "[DONE]":
                            break
                        try:
                            data_json=json.loads(data_str)
                            choices=data_json.get("choices",[])
                            if choices:
                                dalta=choices[0].get("delta",{})
                                content=dalta.get("content","")
                                if content:
                                    yield content
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            yield f"[连接错误]:{str(e)}"

if __name__ == "__main__":
    client=OpenAIClient()
    uid,cid="test_user_http","test_chat_http"
    print("测试开始")
    
    #1.模拟文字块流式输入
    asr_chunks=["我","最","喜欢","吃","的","水果","是","苹果"]
    print(f"1.执行流式预填充（模拟ASR）：")
    for chunk in asr_chunks:
        client.prefill(chunk,user_id=uid,chat_id=cid)
        print(f"{chunk}",end=" ",flush=True)
        time.sleep(0.2) #模拟说话停顿
    prompt_1="你打算帮我买什么口味的冰淇淋？"
    print("Bot:",end="")
    t0 = time.time()
    if_first=True
    for chunk in client.chat(prompt_1,user_id=uid,chat_id=cid,enable_thinking=True):
        if if_first:
            print(f"[TTFT:{time.time()-t0:.3f}s]",end="")
            if_first = False
        print(chunk,end="",flush= True)
    print(f"[Total:{time.time()-t0:.3f}s]")


    print("2.流式输入测试结束，进入手动输入模式")

    while True:
        try:
            prompt = input("\nUser:")
            if not prompt:continue
        except EOFError:
            break
        print("Bot:",end="")
        t0=time.time()
        first=True

        for chunk in client.chat(prompt,user_id=uid,chat_id=cid,enable_thinking=True):
            if first:
                print(f"[TTST:{time.time()-t0:.3f}s]",end="")
                first=False
            print(chunk,end="",flush=True)
        print(f"[EndTime:{time.time()-t0:.3f}s]",end="")
        print("")

                
       
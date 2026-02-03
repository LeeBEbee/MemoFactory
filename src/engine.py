import torch
import os
from peft import PeftModel
from threading import Thread
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer,BitsAndBytesConfig
from config import settings

class LLMEngine:
    def __init__(self):
        print(f"正在加载模型：{settings.MODEL_PATH}...")

        #加载分词器
        #Qwen 需要trust_remote_code=True 来加载特殊的处理逻辑
        self.tokenizer=AutoTokenizer.from_pretrained(
            settings.MODEL_PATH,
            trust_remote_code=True
        )

        #4-bit 量化配置
        bnb_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )

        #加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            settings.MODEL_PATH,
            device_map="auto",
            trust_remote_code=True,
            quantization_config=bnb_config,
            attn_implementation="sdpa" #Pytorch加速
        )

        #预填充设置
        self.kv_cache=None
        self.prefilled_buffer=""#预填充内容暂存容器
        self.has_started_user_turn = False #标记是否已经写入<|im_start|>user

        #根据Config是否挂载LoRA
        if settings.USE_ADAPTER:
            if os.path.exists(settings.ADAPTER_PATH):
                print(f"监测到LoRA开关开启，正在加载权重{settings.ADAPTER_PATH}")
                try:
                    #LoRA权重挂载
                    self.model = PeftModel.from_pretrained(
                        self.model,
                        settings.ADAPTER_PATH
                    )
                    #权重合并
                    self.model = self.model.merge_and_unload()
                    print("LoRA权重合并完成")

                except Exception as e:
                    print(f"LoRA加载失败，退回基座模型。错误:{e}")

        #屏蔽词列表
        self.deny_ids = self.tokenizer.encode("<think>", add_special_tokens=False)

        print(f"{settings.MODEL_PATH}加载完成，引擎就绪")
    
    #重置对话清空cache
    def reset_session(self):
        self.kv_cache=None
        self.prefilled_buffer=""
        self.has_started_user_turn=False
        print("[Engine]对话已重置")
    
    #更新kvcache
    def _forward_input(self,input_ids):
        past_len = 0
        if self.kv_cache is not None:
             past_len = self.kv_cache[0][0].shape[2]
        
        current_len = input_ids.shape[1]
        attention_mask = torch.ones((1, past_len + current_len), device=self.model.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                past_key_values=self.kv_cache,
                use_cache=True,
                attention_mask=attention_mask
            )
            self.kv_cache=outputs.past_key_values

    #预载入历史信息
    def prefill_history(self,history_messages):
        if self.kv_cache is not None:
            return#假设现有cache就是历史
        if not history_messages:
            return
        
        text = self.tokenizer.apply_chat_template(
            history_messages,
            tokenize=False,
            add_generation_prompt=False
        )
        if not text:return
        print(f"[Engine]正在预热历史记录：{len(text)} chars")
        input_ids=self.tokenizer(text,return_tensors="pt",add_special_tokens=False).input_ids.to(self.model.device)
        self._forward_input(input_ids)
        
    #语音信息流式预填充
    def prefill_current_user_stream(self,text_segment:str):
        if not text_segment:return
        tokens_to_feed=[]
        #如果是首轮注入，先注入header
        if not self.has_started_user_turn:
            # Qwen 格式: <|im_start|>user\n 
            header_ids = self.tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
            tokens_to_feed.extend(header_ids)
            self.has_started_user_turn=True
            print("[Engine] 注入 User Header")

        #注入当前文本
        content_ids = self.tokenizer.encode(text_segment,add_special_tokens=False)
        tokens_to_feed.extend(content_ids)

        #记录文本以便于保存历史
        self.prefilled_buffer+=text_segment

        #推理
        if tokens_to_feed:
            input_tensor = torch.tensor([tokens_to_feed],device=self.model.device)
            self._forward_input(input_tensor)
            print(f"[Prefill] 片段: '{text_segment}' (Cache层数: {len(self.kv_cache)})")

    #获取当前填充的文字内容，用于历史保存
    def consume_prefilled_text(self):
        content=self.prefilled_buffer
        self.prefilled_buffer=""
        return content
    
    #基于已有的kvcache继续生成,此时输入不包含messages
    def stream_chat_continue(self,max_tokens:int,temperature:float,enable_thinking:bool = False):
        # 构造 Footer (User结束 + Assistant开始)
        # Qwen: <|im_end|>\n<|im_start|>assistant\n
        footer_text = "<|im_end|>\n<|im_start|>assistant\n"
        if enable_thinking:
             footer_text += "<think>\n" # 如果开启思考
        footer_ids = self.tokenizer.encode(footer_text, add_special_tokens=False)
        input_ids = torch.tensor([footer_ids], device=self.model.device)

        #构造attention mask
        past_len=0
        if self.kv_cache is not None:
            past_len = self.kv_cache[0][0].shape[2]
        current_len = input_ids.shape[1]

        total_len = past_len+current_len
        attention_mask = torch.ones((1, total_len), device=self.model.device)

        #构造位置编码
        cache_position = torch.arange(
            past_len,
            total_len,
            device=self.model.device
        )

        streamer = TextIteratorStreamer(self.tokenizer,skip_prompt=True,skip_special_tokens=True)
        #配置生成参数,部分超参数由官方文档确定
        generation_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            streamer=streamer,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
            top_k=20,
            do_sample=True, #True 让temperature 生效
            past_key_values=self.kv_cache, #传入cache
            cache_position = cache_position,
            use_cache=True,
            suppress_tokens=self.deny_ids if not enable_thinking else None #预填充存在风险，需要手动禁止思考
        )
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        for new_text in streamer:
            yield new_text
        self.reset_session()


    #流式生成逻辑 这里适配qwen3,此时输入包含messages
    def stream_chat(self,messages:list,max_tokens:int,temperature:float,enable_thinking:bool = False):

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking #开启思考模式，回答前输出<think>...</think>思考过程
        )

        #转化为Tensor
        if isinstance(text,list):
            input_ids=torch.tensor([text]).to(self.model.device)
            model_inputs={
                "input_ids":input_ids,
                "attention_mask":torch.ones_like(input_ids)
            }
            print("检测到已分词，转化为Tensor")
        #把字符串转化为数字索引，搬运到GPU上
        else:
            model_inputs=self.tokenizer([text],return_tensors="pt").to(self.model.device)
            print("检测输入为字符串，执行标准分词")

        #创建流式传输器
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True, #不返回问题，只返回答案
            skip_special_tokens=True,
            timeout=None
        )

        #配置生成参数,部分超参数由官方文档确定
        generation_kwargs = dict(
            model_inputs,
            streamer=streamer,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
            top_k=20,
            do_sample=True #True 让temperature 生效
        )

        #多线程执行
        thread=Thread(target=self.model.generate,kwargs=generation_kwargs)
        thread.start()

        #产出数据
        for new_text in streamer:
            yield new_text

#全局单例
llm_engine=LLMEngine()  

if __name__ == "__main__":
    print("开始进行单元测试...")

    #模拟载入历史对话
    sys_msg=[{"role": "system", "content": settings.SYSTEM_PROMPT }]
    llm_engine.prefill_history(sys_msg)


    print("模拟语音输入预填充...")
    llm_engine.prefill_current_user_stream("呜呜呜,")
    llm_engine.prefill_current_user_stream("我想回家,")
    llm_engine.prefill_current_user_stream("我不想去上学,")
    llm_engine.prefill_current_user_stream("我讨厌学校")
    llm_engine.prefill_current_user_stream("你能给我唱首歌吗？")    

    print("预填充已完成,KV Cache已就绪。\n")  
    print("Bot: ",end="",flush=True)

    for chunk in llm_engine.stream_chat_continue(
        max_tokens=1024,
        temperature=0.7,
        enable_thinking=False
    ):
        print(chunk,end="",flush=True)
    print("\n 测试结束")

import os

class Config:
    #模型路径
    MODEL_PATH = "/home1/lixiang/export_models/Qwen3-14B-Qiaoban-20251229"

    #微调加载配置
    USE_ADAPTER = False #加载微调后模型
    ADAPTER_PATH = "code/factory/train/sft/trainer_output/checkpoint-6"

    #使用的卡号
    CUDA_DEVICE= "6"

    #服务地址
    HOST="0.0.0.0"
    PORT=8000

    #默认推理参数
    DEFAULT_MAX_TOKENS=512
    DEFAULT_TEMPERATURE=0.7
    ENABLE_THINKING=False

    #系统提示词，可选
    SYSTEM_PROMPT= "你是一个善解人意，温柔耐心的家庭成员，擅长咨询心理学，正在和你的孩子对话。"

    #历史对话保存路径
    HISTORY_DIR="/home1/lixiang/code/factory-qwen3-8B/history"


settings=Config()
os.environ["CUDA_VISIBLE_DEVICES"]=settings.CUDA_DEVICE


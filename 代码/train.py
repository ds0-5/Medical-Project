import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model
from datasets import Dataset
import json
import os

# 1. 检查GPU（本次训练使用 GPU + 4bit 量化）
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU型号: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ CUDA不可用：7B模型CPU加载需30GB内存，本机只有16GB，无法训练")
    print("   请先升级PyTorch：pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128")
    exit(1)

# 2. 配置本地模型路径
MODEL_NAME = r"C:\Users\36085\OneDrive\Desktop\医疗大模型微调项目\模型\Qwen2.5-7B-Instruct"
DATA_PATH = r"C:\Users\36085\OneDrive\Desktop\医疗大模型微调项目\数据\raw"

# 3. 加载Tokenizer
print("\n加载Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    local_files_only=True
)
tokenizer.pad_token = tokenizer.eos_token

# 4. 加载模型（GPU + 4bit量化，显存约5GB，RTX 5060的8GB可跑）
print("加载模型（GPU + 4bit量化）...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    quantization_config=bnb_config,
    trust_remote_code=True,
    local_files_only=True
)

# 5. 配置LoRA
print("配置LoRA...")
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ==================== 数据加载部分 ====================
print("\n加载数据集...")
data_files = []
if os.path.exists(DATA_PATH):
    for root, dirs, files in os.walk(DATA_PATH):
        for f in files:
            if f.endswith('.jsonl'):
                data_files.append(os.path.join(root, f))
    print(f"找到数据文件: {data_files}")
else:
    print("⚠️ 数据文件夹不存在，请检查路径")

# 如果找不到数据，使用极小样本测试数据
if not data_files:
    print("⚠️ 未找到数据文件，使用内置测试数据（仅用于验证流程）")
    test_data = [
        {"data": ["问：什么是高血压？", "答：高血压是一种常见的心血管疾病。"]},
        {"data": ["问：糖尿病有什么症状？", "答：多饮、多尿、多食、体重下降。"]}
    ]
    dataset = Dataset.from_list(test_data)
else:
    all_data = []
    for file in data_files:
        with open(file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    all_data.append(json.loads(line))
                except:
                    continue
    print(f"共加载 {len(all_data)} 条数据")
    dataset = Dataset.from_list(all_data)

# 只取前 5000 条用于快速测试
dataset = dataset.select(range(min(5000, len(dataset))))

# 格式化数据为 Qwen 的对话模板（适配 HuatuoGPT 的 data 字段格式）
def format_instruction(example):
    if "data" in example and isinstance(example["data"], list) and len(example["data"]) == 2:
        instruction = example["data"][0].replace("问：", "").strip()
        output = example["data"][1].replace("答：", "").strip()
    else:
        instruction = example.get("instruction", example.get("input", ""))
        output = example.get("output", example.get("target", ""))
    text = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
    return {"text": text}

dataset = dataset.map(format_instruction)

# ========== 数据预处理：手动添加 labels ==========
def tokenize_function(examples):
    model_inputs = tokenizer(
        examples["text"],
        truncation=True,
        max_length=512,
        padding=False
    )
    model_inputs["labels"] = model_inputs["input_ids"].copy()
    return model_inputs

tokenized_dataset = dataset.map(tokenize_function, remove_columns=dataset.column_names)
print(f"训练集大小: {len(tokenized_dataset)}")

# ==================== 训练配置 ====================
training_args = TrainingArguments(
    output_dir=r"C:\Users\36085\OneDrive\Desktop\医疗大模型微调项目\日志\checkpoints",
    num_train_epochs=3,
    per_device_train_batch_size=1,          # 8GB显存下调小批次
    gradient_accumulation_steps=4,          # 梯度累积，等效batch_size=4
    save_steps=500,
    logging_steps=50,
    learning_rate=2e-4,
    warmup_steps=100,
    save_total_limit=2,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
)

print("\n开始训练...")
trainer.train()

# 保存 LoRA 权重
model.save_pretrained(r"C:\Users\36085\OneDrive\Desktop\医疗大模型微调项目\模型\微调后的lora权重")
tokenizer.save_pretrained(r"C:\Users\36085\OneDrive\Desktop\医疗大模型微调项目\模型\微调后的lora权重")
print("\n✅ 训练完成！权重已保存到 '模型/微调后的lora权重'")

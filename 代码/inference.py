import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

model_name = r"C:\Users\36085\OneDrive\Desktop\医疗大模型微调项目\模型\Qwen2.5-7B-Instruct"
lora_path = r"C:\Users\36085\OneDrive\Desktop\医疗大模型微调项目\模型\微调后的lora权重"

print("加载分词器...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)

# 基座模型必须 4bit 量化 + GPU（float16 需14GB，8GB显存放不下；4bit 约5GB）
print("加载基座模型（GPU + 4bit量化）...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    quantization_config=bnb_config,
    trust_remote_code=True,
    local_files_only=True
)

print("加载 LoRA 权重...")
model = PeftModel.from_pretrained(base_model, lora_path)
model.eval()

question = "高血压患者应该注意什么？"
prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

print("生成回答...")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

print("\n模型回答：")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

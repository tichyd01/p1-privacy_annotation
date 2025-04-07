from transformers import pipeline
import torch
from awq import AutoAWQForCausalLM


device = -1

def load_model(name):
    device = 0 if torch.cuda.is_available() else -1  
    if name == "Mistral":
        return load_mistral()

def load_mistral():
    model_path = "TheBloke/Mistral-7B-AWQ"

    model = AutoAWQForCausalLM.from_quantized(model_path, device="cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    return pipe
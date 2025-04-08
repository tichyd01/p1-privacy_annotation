from transformers import pipeline
import torch
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer


device = -1

def load_model(name):
    device = 0 if torch.cuda.is_available() else -1  
    if name == "Mistral":
        return load_mistral()
    else:
        return load_mistral()

def load_mistral():
    model_path = "TheBloke/Mistral-7B-v0.1-AWQ"

    model = AutoAWQForCausalLM.from_quantized(model_path, device="cuda" if device == 0 else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    return pipe
from transformers import pipeline
import torch
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import model as mod


def load_model(name): 
    if name == "Mistral":
        return load_mistral()
    else:
        return load_mistral()

def load_mistral():
    model_path = "TheBloke/Mistral-7B-v0.1-AWQ"

    device="cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained((model_path, device = device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    return mod.Mistral(model, tokenizer, device)
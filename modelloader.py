from transformers import pipeline
import torch
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import model


def load_model(name): 
    if name == "Mistral":
        return load_mistral()
    else:
        return load_mistral()

def load_mistral():
    model_path = "TheBloke/Mistral-7B-v0.1-AWQ"

    device="cuda" if torch.cuda.is_available() else "cpu"

    model = AutoAWQForCausalLM.from_quantized(model_path, device = device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    return model.Mistral(model, tokenizer, device)
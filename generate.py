from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


def generate(instruction, system_prompt, model, tokenizer):
    input_text = f"<|INST|>\n{system_prompt}\n<|\INST|>\n{instruction}\n"
    
    encodeds = tokenizer(input_text, return_tensors="pt", add_special_tokens=False)
    
    device="cuda" if torch.cuda.is_available() else "cpu"
    
    model_inputs = encodeds.to(device)
    model.to(device)
    
    generated_ids = model.generate(**model_inputs, max_new_tokens=1000, do_sample=True)
    response = tokenizer.batch_decode(generated_ids)
    
    return response[0]
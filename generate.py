from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


def generate(instruction, system_prompt, pipe):
    input_text = f"<|system|>\n{system_prompt}\n<|user|>\n{instruction}\n<|assistant|>\n"
    
    response = pipe(input_text, max_new_tokens=512)
    return response[0]['generated_text']
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import torch

class Model:
    def generate(self, instruction, system_prompt):
        raise NotImplementedError("Please Implement this method")
        
class Mistral(Model):
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    def generate(self, instruction, system_prompt):
        input_text = f"<s>[INST] {system_prompt} [/INST] {instruction} </s>"        
        encodeds = self.tokenizer(input_text, return_tensors="pt", add_special_tokens=False)
        model_inputs = encodeds.to(self.device)
        
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=1000,
            do_sample=True
        )
        
        response = self.tokenizer.batch_decode(generated_ids)
        
        input_text2 = f"<s>[INST] {system_prompt} [/INST] {instruction} </s>"
        
        encodeds = self.tokenizer(input_text2, return_tensors="pt", add_special_tokens=False)
        model_inputs = encodeds.to(self.device)
        
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=1000,
            do_sample=True
        )
        
        response2 = self.tokenizer.batch_decode(generated_ids)
        print(f"without inst: {response2[0]} \n")
        
        
        return response[0]
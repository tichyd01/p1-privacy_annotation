from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

class Model:
    def generate(instruction, system_prompt):
        raise NotImplementedError("Please Implement this method")
        
class Mistral(Model):
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    def generate(self, instruction, system_prompt):
        input_text = f"<s>[INST] {system_prompt}\n{instruction} [/INST]"
    
        encodeds = tokenizer(input_text, return_tensors="pt", add_special_tokens=False)
        
        device="cuda" if torch.cuda.is_available() else "cpu"
        
        model_inputs = encodeds.to(device)
        model.to(device)
        
        generated_ids = model.generate(**model_inputs, max_new_tokens=1000, do_sample=True)
        response = tokenizer.batch_decode(generated_ids)
        
        return response[0]
    
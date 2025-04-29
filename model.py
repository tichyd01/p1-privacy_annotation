from llama_cpp import Llama
import torch

class Model:
    def generate(self, instruction, system_prompt):
        raise NotImplementedError("Please Implement this method")
        
class Mistral(Model):
    def __init__(self, model):
        self.model = model
    
    def generate(self, text, instruction, system_prompt = "You are a helpful assistant"):
        input_text = [
            { "role": "system", "content": system_prompt},
            { "role": "user", "content": f"Task: {instruction}, Content: {text}"}
        ]        
        
        response = self.model.create_chat_completion(messages = input_text)
        
        return response['choices'][0]['message']['content']
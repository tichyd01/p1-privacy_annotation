from llama_cpp import Llama
import torch
import re
import json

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
        
        
    def decode(self, text):
        match = re.search(r'(\{.*\})', text, re.DOTALL)
        if match:
            json_obj = json.loads(match.group(1))
            return json_obj
        else:
            return json.loads('{"Error": "no json found"}')
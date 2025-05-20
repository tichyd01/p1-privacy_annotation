from llama_cpp import Llama
import torch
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
        decoder = json.JSONDecoder()
        while len(text)>0:
            try:
                start = text.index('{')
            except ValueError:
                break #no "{" found, therefore there cant be a json in the text
            try:
                json_obj, idx = decoder.raw_decode(text[start:])
                return json_obj #valid json found
            except json.JSONDecodeError:
                text = text[start+1:] #the possible json was not a valid instance
        return json.loads('{"Error": "no json found"}')
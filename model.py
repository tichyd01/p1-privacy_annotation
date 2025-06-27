from llama_cpp import Llama
import torch
import json
import spacy

from transformers import pipeline
import torch
#from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import model as mod
from llama_cpp import Llama

class Model:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
    
    
    """
    has the model do inference
    the model will get text and instruction and build a prompt from those
    the system prompt for the model will be given by the system_prompt variable

    Parameters:
        text (String): the text over which inference is wanted
        instruction (String): the task-prompt that the model will get
        system_prompt (String): the system_prompt that the model will get

    Returns:
        String: a string of what the model returned, at best in json format
        
    Raises:
        NotImplementedError: When the function is called on the parent class.
    """
    def generate(self, text, instruction, system_prompt, temperature):
        raise NotImplementedError("Please Implement this method")
        
     
    """
    transform the output of the model into a json

    Parameters:
        text (String): the text, from which the json should be extrapolated

    Returns:
        dict: a dictionary, containing the json object
        
    Raises:
        NotImplementedError: When the function is called on the parent class.
    """
    def decode(self, text):
        raise NotImplementedError("Please Implement this method")

        
    """
    In order to get structured input for the model, we create a json that should be filled out by the model
    the json will be a list of sentences, with each sentence-object containing a String of its content and an empty "type" field as well.

    Parameters:
        string (String): string, that should be transformed to json format

    Returns:
        String: a string in json format
    """
    def get_json_from_string(self, string):
        doc = self.nlp(string)
        sentences = []
        for sent in doc.sents:
            json_obj = {
                "type": [],
                "text": str(sent)
            }
            sentences.append(json_obj)
        res = {"text": sentences}
        return json.dumps(res)
        
        
        
class Mistral(Model):
    def __init__(self):
        super().__init__()
        
        model_path = "QuantFactory/Mistral-7B-Instruct-v0.1-GGUF"
        
        self.model = Llama.from_pretrained(
            repo_id="QuantFactory/Mistral-7B-Instruct-v0.1-GGUF",
            filename="Mistral-7B-Instruct-v0.1.Q2_K.gguf",
            n_gpu_layers=-1,
            n_ctx=4096,
        )
        self.model.verbose = False
       
       
    """
    has the model do inference
    the model will get text and instruction and build a prompt from those
    the system prompt for the model will be given by the system_prompt variable

    Parameters:
        text (String): the text over which inference is wanted
        instruction (String): the task-prompt that the model will get
        system_prompt (String): the system_prompt that the model will get

    Returns:
        String: a string of what the model returned, at best in json format
        
    Raises:
        NotImplementedError: When the function is called on the parent class.
    """
    def generate(self, text, instruction, system_prompt = "You are a helpful assistant", temperature = 0.8):
        text_json = self.get_json_from_string(text)
        input_text = [
            { "role": "system", "content": system_prompt},
            { "role": "user", "content": f"Task: {instruction}, Content: {text_json}"}
        ]        
        
        response = self.model.create_chat_completion(
            messages = input_text,
            temperature = temperature,
            max_tokens = 1024
        )
        
        return response['choices'][0]['message']['content']
        
        
    """
    transform the output of the model into a json

    Parameters:
        text (String): the text, from which the json should be extrapolated

    Returns:
        dict: a dictionary, containing the json object
        
    Raises:
        NotImplementedError: When the function is called on the parent class.
    """
    def decode(self, text):
        decoder = json.JSONDecoder()
        while len(text)>0:
            try:
                start = text.index('{')
            except ValueError:
                break #no "{" found, therefore there cant be a json in the text
            try:
                json_obj, idx = decoder.raw_decode(text[start:])
                if "text" in json_obj and "type" in json_obj:
                    if isinstance(json_obj["text"], list) and isinstance(json_obj["type"], list):
                        return json_obj #valid json found
                    else:
                        text = text[start+1:] #the possible json was not a valid instance
                else:
                    text = text[start+1:] #the possible json was not a valid instance
            except json.JSONDecodeError:
                text = text[start+1:] #the possible json was not a valid instance
        return json.loads('{"Error": "no json found"}')
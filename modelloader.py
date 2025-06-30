from transformers import pipeline
import torch
#from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import model as mod
from llama_cpp import Llama


"""
loads a model

Parameters:
    name (String): the identifier of the model

Returns:
    Model: the custom model class, containing this specific model
"""

def load_model(name): 
    if name == "Mistral":
        return mod.Mistral()
    if name == "Llama":
        return mod.Llama()
    else:
        return mod.Mistral()
     


    


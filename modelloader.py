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
     


#not necessary anymore, do not forget to remove
"""
loads the mistral - model

Parameters:

Returns:
    Mistral: the custom model class, containing this specific model
"""     
"""
def load_mistral():
    model_path = "QuantFactory/Mistral-7B-Instruct-v0.1-GGUF"

    llm = Llama.from_pretrained(
        repo_id="QuantFactory/Mistral-7B-Instruct-v0.1-GGUF",
        filename="Mistral-7B-Instruct-v0.1.Q2_K.gguf",
        n_gpu_layers=-1,
        n_ctx=1024
    )
    
    return mod.Mistral(llm)
"""
    


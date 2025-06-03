import os

def get_prompts(prompt_path, system_prompt_path, iteration_prompt_path):
    prompt = ""
    system_prompt = ""
    if os.path.exists(prompt_path):
        with open(prompt_path, "r", encoding="utf-8") as f:
            prompt = f.read()
    else:
        raise Exception(f"No file exists at this path: {prompt_path}")
    
    if os.path.exists(system_prompt_path):
        with open(system_prompt_path, "r", encoding="utf-8") as f:
            system_prompt = f.read()
    else:
        raise Exception(f"No file exists at this path: {system_prompt_path}")
        
    if os.path.exists(iteration_prompt_path):
        with open(iteration_prompt_path, "r", encoding="utf-8") as f:
            iteration_prompt = f.read()
    else:
        raise Exception(f"No file exists at this path: {iteration_prompt_path}")
        
    prompt = prompt.strip()
    system_prompt = system_prompt.strip()
    iteration_prompt = iteration_prompt.strip()
    return (prompt, system_prompt, iteration_prompt)
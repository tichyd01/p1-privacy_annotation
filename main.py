import datasets
import os
import json

import dataloader
import settings
import modelloader
import model
import promptloader



if __name__ == "__main__":
    args = settings.Settings(settings.parse_arguments())
    
    (prompt, system_prompt) = promptloader.get_prompts(args.args.prompt, args.args.system_prompt)

    ds = dataloader.Dataloader.load_data(args.args.dataset, args.args.split)

    model = modelloader.load_model(args.args.model)
    
    reviews = []
    responses = []
    
    sample_count = args.args.samples
    
    for x in range(sample_count):
        sample_review = ds[x]["text"]
        response = model.generate(sample_review, prompt, system_prompt)
        reviews.append(sample_review)
                
        decoded = model.decode(response)
        review_json = {
            "id": ds[x]["id"],
            "annotated": decoded["text"],
            "full_review": sample_review
        }
        
        responses.append(review_json)
        
        
    print(responses)
    
    try:
        output_dir = args.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        inference_file = os.path.join(output_dir, f"annotated_{args.args.dataset}/{args.args.split}.json")
        out_file = open(f"inference_file", "w")
        json.dump(responses, out_file, indent="\t")
        out_file.close()
        
        settings_file = os.path.join(output_dir, f"settings-annotated_{args.args.dataset}/{args.args.split}.txt")
        with open(settings_file, "w") as f:
            f.write(f"Dataset: {args.args.dataset}\n")
            f.write(f"Split: {args.args.split}\n")
            f.write(f"Used Samples: {args.args.samples}\n")
            f.write(f"Model: {args.args.model}\n")
            f.write(f"Prompt file: {args.args.prompt}\n")
            f.write(f"Prompt: {prompt}\n")
            f.write(f"System prompt file: {args.args.system_prompt}\n")
            f.write(f"System Prompt: {system_prompt}\n")
            f.write(f"Output dir: {output_dir}\n")


        
        
    except TypeError as e:
        print("Error savong Results:", e)
    
    
    """sample_review = ds[41]["text"]
    response = model.generate(sample_review, prompt, system_prompt)
    reviews.append(sample_review)
    responses.append(response)
    
    for x in range(sample_count+1):
        print("review: ")
        print(reviews[x])
        print("response: ")
        print(responses[x])
        print("-------------")"""
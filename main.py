import datasets
import os
import json
from datetime import datetime

import dataloader
import settings
import modelloader
import model
import promptloader
import dataset

from tqdm import tqdm




if __name__ == "__main__":
    args = settings.Settings(settings.parse_arguments())
    
    #get the prompts from their respective files
    (prompt, system_prompt, second_prompt) = promptloader.get_prompts(args.args.prompt, args.args.system_prompt, args.args.iteration_prompt)
    
    #how many iterations we want to perform
    sample_count = args.args.samples
    
    #start index
    start = args.args.start_idx
    
    #get the dataset
    ds = dataloader.Dataloader.load_data(args.args.dataset, args.args.split, start, sample_count)

    #load model
    model = modelloader.load_model(args.args.model)
    
    #get the temperature
    temperature = args.args.temperature
    
    #lists to sve into
    reviews = []
    responses = []
    
    inference_times = []
    try_list = []
    
    for sample_review, datapoint in tqdm(ds):
        
        tries = 1
        
        #inference
        before_time = datetime.now()
        response = model.generate(sample_review, prompt, system_prompt, temperature)
        after_time = datetime.now()
        
        
        #time measurement
        elapsed = after_time - before_time
        
        #get the json object for the annotated review
        decoded = model.decode(response)
        if "Error" in decoded:
            tqdm.write("\n\n----------------")
            tqdm.write("found Error")
            tqdm.write("Review:")
            tqdm.write(sample_review)
            tqdm.write("Inference:")
            tqdm.write(response)
            #inference
            before_time = datetime.now()
            response = model.generate(sample_review, second_prompt, system_prompt, temperature)
            after_time = datetime.now()
                        
            decoded = model.decode(response)
            
            if "Error" in decoded:
                tqdm.write("second try error:")
                tqdm.write(response)
            tqdm.write("----------------\n\n")
            
            #time measurement
            elapsed += after_time - before_time
            tries+=1
            
        inference_times.append(elapsed.total_seconds())
        try_list.append(tries)

        
        #build a json object fo the whole datapoint again
        review_json = ds.generate_json(decoded, datapoint)
        
        responses.append(review_json)
        
        #save the read review
        reviews.append(sample_review)
        
        
    print(responses)
    
    #write results to file
    try:
        output_dir = args.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        inference_file = os.path.join(output_dir, f"annotated_{args.args.dataset}-{args.args.split}.json")
        out_file = open(inference_file, "w")
        json.dump(responses, out_file, indent="\t")
        out_file.close()
        
        settings_file = os.path.join(output_dir, f"settings-annotated_{args.args.dataset}-{args.args.split}.txt")
        with open(settings_file, "w") as f:
            f.write(f"Dataset: {args.args.dataset}\n")
            f.write(f"Split: {args.args.split}\n")
            f.write(f"Used Samples: {args.args.samples}\n")
            f.write(f"Model: {args.args.model}\n")
            f.write(f"Prompt file: '{args.args.prompt}'\n")
            f.write(f"Prompt: '{prompt}'\n")
            f.write(f"System prompt file: '{args.args.system_prompt}'\n")
            f.write(f"System Prompt: '{system_prompt}'\n")
            f.write(f"Output dir: {output_dir}\n")
            
        times_file = os.path.join(output_dir, f"inference_times_{args.args.dataset}-{args.args.split}.txt")
        complete_time = sum(inference_times)
        mean_time = complete_time/len(inference_times)
        with open(times_file, "w") as f:
            f.write(f"Mean time: {mean_time}s\n")
            f.write(f"Complete time: {complete_time}s\n")
            f.write(f"Distinct times:\n")
            for idx, time in enumerate(inference_times):
                f.write(f"   {idx}: {time}, {try_list[idx]} tries\n")

        
        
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
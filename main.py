import datasets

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
        
        print(response)
        
        decoded = model.decode(response)
        review_json = {
            "id": ds[x]["id"],
            "annotated": decoded,
            "full_review": sample_review
        }
        
        responses.append(review_json)
        
        
    print(responses)
    
    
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
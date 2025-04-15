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

    sample_review = ds[0]["text"]
    print(sample_review)

    response = model.generate(sample_review, prompt, system_prompt)
    print(response)
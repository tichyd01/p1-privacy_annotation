import pandas as pd

import dataloader
import settings
import modelloader
import generate

args = settings.Settings(settings.parse_arguments())

df = dataloader.Dataloader.load_data(args.args.dataset, args.args.split)
#print(df.head())

#print(args.args.model)

model, tokenizer = modelloader.load_model(args.args.model)

system_prompt = "Summarize this review in one sentence:"
sample_review = df.iloc[0]["text"]
print(sample_review)

response = generate.generate(sample_review, system_prompt, model, tokenizer)
print(response)
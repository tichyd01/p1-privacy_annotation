import pandas as pd

import dataloader
import settings
import modelloader
import model

args = settings.Settings(settings.parse_arguments())

df = dataloader.Dataloader.load_data(args.args.dataset, args.args.split)

model = modelloader.load_model(args.args.model)

system_prompt = "Summarize this review in one sentence and dont write more or less than one sentence: "
sample_review = df.iloc[0]["text"]
print(sample_review)

response = model.generate(sample_review, system_prompt)
print(response)
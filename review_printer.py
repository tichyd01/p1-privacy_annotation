import pandas as pd

import dataloader
import settings
import promptloader


args = settings.Settings(settings.parse_arguments())
ds = dataloader.Dataloader.load_data(args.args.dataset, args.args.split)
print(ds)

(prompt, system_prompt) = promptloader.get_prompts(args.args.prompt, args.args.system_prompt)

print(prompt)
print(system_prompt)



review_id = 0
for x in range(100):
    print(ds[x])
    if ds[x]["id"] == 'en_0915276':
        review_id = x
print(review_id)
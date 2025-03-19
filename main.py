import pandas as pd

import dataloader
import settings

args = settings.Settings(settings.parse_arguments())

df = dataloader.Dataloader.load_data(args.args.dataset, args.args.split)
print(df.head())
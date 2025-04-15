import pandas as pd

import dataloader
import settings

args = settings.Settings(settings.parse_arguments())
ds = dataloader.Dataloader.load_data(args.args.dataset, args.args.split)
print(ds)


for x in range(100):
    print(ds[x])
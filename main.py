import pandas as pd

import dataloader

df = dataloader.Dataloader.getBSD()
print(df.head())
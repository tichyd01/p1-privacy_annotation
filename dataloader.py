import pandas as pd
from datasets import load_dataset

class Dataloader:
    
    @staticmethod
    def load_data(dataset_name, split):
        if dataset_name == "BSD":
            return Dataloader.getBSD(split)
        elif dataset_name == "amazon_multilingual_reviews":
            return Dataloader.get_amazon_multilingual_reviews(split)
        else:
            return Dataloader.get_amazon_multilingual_reviews(split)
    
    
    BSD_url = "https://raw.githubusercontent.com/tsuruoka-lab/BSD/050fd4241da458377c1ce26b2c31b0af0a20e444/test.json"
    
    @staticmethod 
    def getBSD(split):
        df = pd.read_json(Dataloader.BSD_url)
        return df
    
    @staticmethod
    def get_amazon_multilingual_reviews(split):
        if split is None or split == "all":
            dataset = load_dataset("SetFit/amazon_reviews_multi_en")
            
            df_train = dataset["train"].to_pandas()
            df_test = dataset["test"].to_pandas()
            df_val = dataset["validation"].to_pandas()
            
            df = pd.concat([df_train, df_test, df_val])
            return df
        else: 
            df = load_dataset("SetFit/amazon_reviews_multi_en", split = split).to_pandas()
            return df
        
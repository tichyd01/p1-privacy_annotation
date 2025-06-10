import pandas as pd
from datasets import load_dataset, concatenate_datasets

import dataset as ds

class Dataloader:
    
    """
    returns a dataset that we can work on

    Parameters:
        dataset_name (String): name of the dataset, as seen in the "help" menu
        split (String): the split we want to download from that dataset.

    Returns:
        Dataset: a subclass of Dataset, that will abstract the one we just downloaded
        
    Raises:
        NotImplementedError: When the dataset is not implemented.
    """
    @staticmethod
    def load_data(dataset_name, split):
        if dataset_name == "BSD":
            return Dataloader.getBSD(split)
        elif dataset_name == "amazon_multilingual_reviews":
            return Dataloader.get_amazon_multilingual_reviews(split)
        else:
            return Dataloader.get_amazon_multilingual_reviews(split)
    
    
    BSD_url = "https://raw.githubusercontent.com/tsuruoka-lab/BSD/050fd4241da458377c1ce26b2c31b0af0a20e444/test.json"
    
    
    """
    returns a dataset that we can work on

    Parameters:
        split (String): the split we want to download from that dataset.

    Returns:
        Dataset: a subclass of Dataset, that will abstract the one we just downloaded
        
    Raises:
        NotImplementedError: every time
    """
    @staticmethod 
    def getBSD(split):
        raise NotImplementedError("we need to have a dataset class implementation for BSD first")
        """if split is None or split == "all":
            train_ds = load_dataset("json", data_files = f"https://raw.githubusercontent.com/tsuruoka-lab/BSD/050fd4241da458377c1ce26b2c31b0af0a20e444/train.json")
            test_ds = load_dataset("json", data_files = f"https://raw.githubusercontent.com/tsuruoka-lab/BSD/050fd4241da458377c1ce26b2c31b0af0a20e444/test.json")
            val_ds = load_dataset("json", data_files = f"https://raw.githubusercontent.com/tsuruoka-lab/BSD/050fd4241da458377c1ce26b2c31b0af0a20e444/dev.json")
            
            full_dataset = concatenate_datasets([train_ds["train"], test_ds["train"], val_ds["train"]])
            return full_dataset
            
        if split == "validation":
            split = "dev"
            
        ds = load_dataset("json", data_files = f"https://raw.githubusercontent.com/tsuruoka-lab/BSD/050fd4241da458377c1ce26b2c31b0af0a20e444/{split}.json")
        return ds["train"]"""
    
    
    """
    returns a dataset that we can work on

    Parameters:
        split (String): the split we want to download from that dataset.

    Returns:
        Dataset: a subclass of Dataset, that will abstract the one we just downloaded
        
    Raises:
        NotImplementedError: When the dataset is not implemented.
    """
    @staticmethod
    def get_amazon_multilingual_reviews(split):
        if split is None or split == "all":
            dataset = load_dataset("SetFit/amazon_reviews_multi_en")
            
            train_ds = dataset["train"]
            test_ds = dataset["test"]
            val_ds = dataset["validation"]
            
            full_dataset = concatenate_datasets([train_ds, test_ds, val_ds])
            
            return ds.Amazon_reviews_dataset(full_dataset)
        else: 
            return ds.Amazon_reviews_dataset(load_dataset("SetFit/amazon_reviews_multi_en", split = split))
        
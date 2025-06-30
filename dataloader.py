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
    def load_data(dataset_name, split, start, reviewcount):
        if dataset_name == "amazon_multilingual_reviews":
            return ds.Amazon_reviews_dataset(split, start, reviewcount)
        else:
            return ds.Amazon_reviews_dataset(split, start, reviewcount)
    
    
        
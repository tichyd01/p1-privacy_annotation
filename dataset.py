import json
import Levenshtein

from datasets import load_dataset, concatenate_datasets
import dataset as ds


class Dataset:
    
    def __iter__(self):
        raise NotImplementedError("Please Implement this method")
        
    def __len__(self):
        raise NotImplementedError("Please Implement this method")
    
    """
    Gives us the next element in the iterable.

    Parameters:
        none

    Returns:
        String: Text of the datapoint
        dict: Whole next element in the iterable

    Raises:
        NotImplementedError: When called on the parent-class.
    """
    def __next__(self):
        raise NotImplementedError("Please Implement this method")
        
    """
    Generates a json object for the new, annotated datapoint.

    Parameters:
        decoded (dict): the annotated text returned by the model and model encoder
        datapoint (dict): a datapoint as returned by get_next()

    Returns:
        dict: the whole dictionary for this datapoint, now annotated

    Raises:
        NotImplementedError: When called on the parent-class.
    """
    def generate_json(self, decoded, datapoint):
        raise NotImplementedError("Please Implement this method")
    
    """
    Calculates the edit distance between the two inputs. First creates the fulll text for "inference" and then the distance.

    Parameters:
        string (String): the original text from the datapoint
        inference (list<dict>): a list of annotated sentences, each dict needs to contain a ["text"] qualifier

    Returns:
        float: the edit distance
    """
    def calculate_edit_distance(self, string, inference):
        inference_string = " ".join(sentence["text"] for sentence in inference)
        
        return Levenshtein.distance(string, inference_string)
                
        
        
class Amazon_reviews_dataset(Dataset):
    def __init__(self, split, start, count):
        if split is None or split == "all":
            dataset = load_dataset("SetFit/amazon_reviews_multi_en")
            
            train_ds = dataset["train"]
            test_ds = dataset["test"]
            val_ds = dataset["validation"]
            
            self.dataset = concatenate_datasets([train_ds, test_ds, val_ds])
            
        else: 
            self.dataset = load_dataset("SetFit/amazon_reviews_multi_en", split = split)
        
        self.start = start
        self.length = len(self.dataset)
        self.idx = start
        self.end = start+count
        
        
    def __len__(self):
        return min(self.length - self.start, self.end - self.start)
        
    def __iter__(self):
        return self    
    
    """
    Gives us the next element in the iterable.

    Parameters:
        none

    Returns:
        String: Text of the datapoint
        dict: Whole next element in the iterable

    Raises:
        NotImplementedError: When called on the parent-class.
    """
    def __next__(self):
        if self.idx < self.length and self.idx < self.end:
            datapoint = self.dataset[self.idx]
            self.idx += 1
            return datapoint["text"], datapoint        
        else:
            raise StopIteration

        
    """
    Generates a json object for the new, annotated datapoint.

    Parameters:
        decoded (dict): the annotated text returned by the model and model encoder
        datapoint (dict): a datapoint as returned by get_next()

    Returns:
        dict: the whole dictionary for this datapoint, now annotated

    Raises:
        NotImplementedError: When called on the parent-class.
    """
    def generate_json(self, decoded, datapoint):  
        review_json = {
            "id": datapoint["id"],
            "full_review": datapoint["text"],
            "label": datapoint["label"],
            "label_text": datapoint["label_text"]
        }
        if "Error" in decoded:
            review_json["Error"] = decoded["Error"]
        else:
            review_json["annotated"] = decoded["text"]
            review_json["edit_distance"] = self.calculate_edit_distance(datapoint["text"], decoded["text"])
            
        return review_json
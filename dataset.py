import json
import Levenshtein

class Dataset:
    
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
    def get_next(self):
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
    def __init__(self, dataset):
        self.dataset = dataset
        self.idx = 0
        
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
    def get_next(self):
        datapoint = self.dataset[self.idx]
        self.idx += 1
        return datapoint["text"], datapoint        

        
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
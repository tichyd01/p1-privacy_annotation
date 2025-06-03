import json
import Levenshtein

class Dataset:
    def get_next(self):
        raise NotImplementedError("Please Implement this method")
        
    def generate_json(self, decoded, datapoint):
        raise NotImplementedError("Please Implement this method")
    
    def calculate_edit_distance(self, string, inference):
        inference_string = " ".join(sentence["text"] for sentence in inference)
        
        return Levenshtein.distance(string, inference_string)
                
        
        
class Amazon_reviews_dataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.idx = 0
        
    #as per iterator pattern: get the next element fron the dataset
    def get_next(self):
        datapoint = self.dataset[self.idx]
        self.idx += 1
        return datapoint["text"], datapoint        

        
    #decoded is the returned json from the model decoder, datapoint the full datapoint that is given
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
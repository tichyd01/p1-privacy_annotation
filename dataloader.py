import pandas as pd

class Dataloader:
    BSD_url = "https://raw.githubusercontent.com/tsuruoka-lab/BSD/050fd4241da458377c1ce26b2c31b0af0a20e444/test.json"
    
    @staticmethod 
    def getBSD():
        df = pd.read_json(Dataloader.BSD_url)
        return df
    
import pandas as pd

class Dataloader{
    BSD_url = https://github.com/tsuruoka-lab/BSD/def.json
    
    def getBSD():
        df = pd.read_json(BSD_url)
        return df
    
}
import argparse

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str, 
        help="specify the dataset you want to use"
        )
    parser.add_argument(
        "--split", 
        type=str, 
        choices = ["train", "test", "validation", "all"],
        help="specify which split of the data you want to use"
        )
    parser.add_argument(
        "--model",
        type=str,
        help="specify what model you want to use"
        )
    return parser.parse_args()
    
class Settings(object):
    
    def __init__(self, args):
        self.args = args
import argparse

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str, 
        choices = ["amazon_multilingual_reviews"],
        default = "amazon_multilingual_reviews",
        help = "specify the dataset you want to use"
        )
    parser.add_argument(
        "--samples",
        type=int,
        default = 100,
        help = "specify how many samples should be used"
    )
    parser.add_argument(
        "--split", 
        type=str, 
        choices = ["train", "test", "validation", "all"],
        default = "all",
        help = "specify which split of the data you want to use"
        )
    parser.add_argument(
        "--start_idx", 
        type=int, 
        default = 0,
        help = "specify at which index of the dataset to start"
        )
    parser.add_argument(
        "--model",
        type=str,
        choices = ["Mistral", "Llama"],
        default = "Mistral",
        help = "specify what model you want to use"
        )
    parser.add_argument(
        "--temperature",
        type=float,
        default = 0.8,
        help = "specify what temperature the model should use for inference"
        )
    parser.add_argument(
        "--prompt",
        type=str,
        default = "./defining_private_info_prompt.txt",
        help = "specify the path to a file which contains the prompt"
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default = "./system_prompt.txt",
        help = "specify the path to a file which contains the system prompt"
    )
    parser.add_argument(
        "--iteration_prompt",
        type=str,
        default = "./defining_private_info_prompt.txt",
        help = "specify the path to a file which contains the prompt with which to query if the first one failed"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default = "./testing_output",
        help = "specify the path to the output dir in which we want to write"
    )
    return parser.parse_args()
    
class Settings(object):
    
    def __init__(self, args):
        self.args = args
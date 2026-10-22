import os
#os.environ["HF_HUB_OFFLINE"] = "1"  # enable the offline mode
#os.environ["HF_DATASETS_OFFLINE"] = "1"  # forbid hugging face from downloading anything
from datasets import load_dataset 

# a loading helper to retrieve the FiQA dataset
def get_fiqa_dataset(base_dir: str):
    ds = load_dataset("vibrantlabsai/fiqa", "main", cache_dir=base_dir)
    return ds

# a loading helper for SQuAD question answering dataset
def get_squad_dataset(base_dir: str):
    ds = load_dataset("rajpurkar/squad", cache_dir=base_dir)
    return ds

# add an execution block 
if __name__ == "__main__":
    import os
    data_dir = "./data"
    os.makedirs(data_dir, exist_ok=True)
    
    print("Fetching SQuAD...")
    squad = get_squad_dataset(data_dir)
    print("SQuAD loaded successfully:", squad)

    print("Fetching FiQA...")
    fiqa = get_fiqa_dataset(data_dir)
    print("FiQA loaded successfully:", fiqa)
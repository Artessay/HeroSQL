import json
import torch

def load_eval_dataset(dataset_name: str, mode: str):
    assert mode in ['train', 'dev']
    data_path = f'data/processed/{dataset_name}-{mode}-eval.json'
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return data

def load_plan_dataset(dataset_name: str, mode: str):
    assert mode in ['train', 'dev']
    data_path = f'data/processed/{dataset_name}-{mode}-plan.pt'

    return torch.load(data_path, weights_only=False)

def load_triple_stream_dataset(dataset_name: str, mode: str, tight_format: bool = True):
    """Compatibility adapter for the former four-parallel-list API."""
    from src.dataset.repository import TripleStreamRepository

    examples = TripleStreamRepository(
        dataset_name,
        mode,
        tight_format=tight_format,
    ).load()
    return (
        [example.schema_text for example in examples],
        [example.question_text for example in examples],
        [example.graph for example in examples],
        [example.label for example in examples],
    )

if __name__ == '__main__':
    schema_list, question_list, graph_list = load_triple_stream_dataset('bird', 'dev')
    print(schema_list[0])
    print('-'*10)
    print(question_list[0])
    print('-'*10)
    print(graph_list[0])

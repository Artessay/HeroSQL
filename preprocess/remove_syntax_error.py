import json
import os

from tqdm import tqdm

from src.dataset.sample_identity import with_record_identity
from src.utils import seed_everything


def make_item(
    data,
    item,
    question_id,
    *,
    dataset_name,
    mode,
    source_index,
    candidate_index,
):
    source = with_record_identity(
        data,
        dataset_name=dataset_name,
        mode=mode,
        source_index=source_index,
        include_sample_id=False,
    )
    record = {
        'question_id': question_id,
        'candidate_index': candidate_index,
        'db_id': data['db_id'] if 'db_id' in data else 'mimic_iv',
        'question': data['question'],
        'evidence': data['evidence'] if 'evidence' in data else '',
        'difficulty': data['difficulty'] if 'difficulty' in data else '',
        'db_path': data['db_path'],
        'gold': data['SQL'] if 'SQL' in data else data['query'],
        'pred': item['sql'],
        'status': item['status'],
        'source_example_id': source['source_example_id'],
        'split_group_id': source['split_group_id'],
    }
    return with_record_identity(record)

def run(args):
    seed_everything(2025)

    # prepare dataset
    dataset_name, model_name, mode = args.dataset, args.model, args.mode
    model_name = model_name.split('/')[-1]
    input_path = f'results/eval/{dataset_name}-{model_name}-{mode}-status.json'
    with open(input_path, 'r') as f:
        data_list = json.load(f)

    question_id = 0
    save_data_list = []
    for source_index, data in enumerate(tqdm(data_list)):
        answer_list = data['answer']
        item_list = []
        for candidate_index, item in enumerate(answer_list):
            if item['status'] not in ['Success', 'Semantic Error']:
                continue
            item_list.append(
                make_item(
                    data,
                    item,
                    question_id,
                    dataset_name=dataset_name,
                    mode=mode,
                    source_index=source_index,
                    candidate_index=candidate_index,
                )
            )
            question_id += 1
        save_data_list.extend(item_list)

    save_path = f'results/eval/{dataset_name}-{mode}-semantic.json'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(save_data_list, f, indent=4)

if __name__ == '__main__':
    import dotenv
    dotenv.load_dotenv()

    from src.utils.params import get_args
    args = get_args()
    args.model = "Qwen/Qwen2.5-Coder-7B-Instruct"
    run(args)

import os
import torch
from pathlib import Path

from src.analyzer import LogicalAnalyzer
from src.dataset import TripleStreamDataset
from src.meta import DBMetaAgent
from src.model import TripleFusionLightningModule, Sanvast
from src.utils import find_project_root

PROJECT_PATH = find_project_root(Path(__file__).resolve())

def load_checkpoint(method_name: str, embedding_model_name: str):
    # determine checkpoint path
    embedding_model_abbr = embedding_model_name.split('/')[-1]    
    checkpoint_path = os.path.join(PROJECT_PATH, f"checkpoints/{method_name}/all_{embedding_model_abbr}_2025.ckpt")
    assert os.path.exists(checkpoint_path), f"[error] No checkpoint found for {method_name} on {checkpoint_path}."
    
    # load state dict
    lightning_module = TripleFusionLightningModule.load_from_checkpoint(checkpoint_path)
    # return lightning_module.model
    model = lightning_module.model
    model.__class__ = Sanvast
    return model

class SemanticChecker:
    def __init__(
        self, 
        method_name: str = "lope",
        embedding_model_name: str = "/data/google/embeddinggemma-300m",
    ):
        self.model = load_checkpoint(method_name, embedding_model_name)
        self.model.eval()

        self.analyzer = LogicalAnalyzer()
        self.meta_agent = DBMetaAgent()
        self.dataset_processor = TripleStreamDataset(
            dataset_name="bird",
            mode="debug",
            method_name=method_name,
            embedding_model_name=embedding_model_name
        )

    def __call__(self, db_name: str, question: str, sql: str):
        sql = sql.strip().rstrip(';')   # remove trailing semicolon
        db_path = os.path.join(PROJECT_PATH, f'data/bird/dev/dev_databases/{db_name}/{db_name}.sqlite')

        # fetch necessary info
        schema = self.meta_agent.get_schema(db_path, tight_format=True)
        graph = self.analyzer.get_query_plan(db_path, sql)
        if graph is None:
            return {
                "score": 1.0,
                "logical_plan": "",
            }
        logical_plan = self.analyzer.calcite_client.sql_to_logical_plan(db_path, sql)

        # encode inputs 
        graph_enc = self.dataset_processor.process_graph(graph)
        batch_data = [{
            "schema_text": schema,
            "question_text": question,
            "sql_text": sql,
            "graph": graph_enc,
            "label": 0, # dummy label, not used in inference
        }]
        batch_inputs = self.dataset_processor.multimodal_collate_fn(batch_data)
        batch_inputs.pop("labels")
        batch_inputs = {k: v.to('cuda') for k, v in batch_inputs.items()}

        with torch.no_grad():
            result = self.model(**batch_inputs)
        probs = result['probs']
        prob = probs[0].item()

        nodes_probs = result['nodes_probs']
        nodes_probs = nodes_probs.tolist()
        nodes_properties = [
            f"{graph.types[idx]}({graph.properties[idx]})"
            for idx in range(len(nodes_probs))
        ]
        
        return {
            "score": prob,
            "logical_plan": logical_plan,
            "node_scores": nodes_probs,
            "node_properties": nodes_properties,
        }

if __name__ == "__main__":
    from src.utils.utils import seed_everything
    seed_everything(2025)

    sc = SemanticChecker()

    # case 0 (correct sql)
    result = sc(
        db_name="california_schools",
        question="What is the highest eligible free rate for K-12 students in the schools in Alameda County?",
        sql="SELECT MAX(`Free Meal Count (K-12)` / `Enrollment (K-12)`) AS HighestEligibleFreeRate FROM frpm WHERE `County Name` = 'Alameda';"
    )
    print(result) 
    exit(0)

    # case 1 (correct sql)
    result = sc(
        db_name="california_schools",
        question="What is the highest eligible free rate for K-12 students in the schools in Alameda County?",
        sql="SELECT `Free Meal Count (K-12)` / `Enrollment (K-12)` FROM frpm WHERE `County Name` = 'Alameda' ORDER BY (CAST(`Free Meal Count (K-12)` AS REAL) / `Enrollment (K-12)`) DESC LIMIT 1"
    )
    print(result) 

    # case 2 (wrong sql)
    result = sc(
        db_name="california_schools",
        question="What is the highest eligible free rate for K-12 students in the schools in Alameda County?",
        sql="SELECT `Enrollment (K-12)` FROM frpm WHERE `County Name` = 'Alameda' ORDER BY (CAST(`Free Meal Count (K-12)` AS REAL) / `Enrollment (K-12)`)"
    )
    print(result) 

    # case 3 (correct sql)
    result = sc(
        db_name="california_schools",
        question="Please list the lowest three eligible free rates for students aged 5-17 in continuation schools.",
        sql="SELECT `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` FROM frpm WHERE `Educational Option Type` = 'Continuation School' AND `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` IS NOT NULL ORDER BY `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` ASC LIMIT 3",
    )
    print(result) 

    # case 4 (wrong sql)
    result = sc(
        db_name="california_schools",
        question="Please list the lowest three eligible free rates for students aged 5-17 in continuation schools.",
        sql="SELECT `Free Meal Count (Ages 5-17)`, `Enrollment (Ages 5-17)` FROM frpm WHERE `Educational Option Type` = 'Continuation School' AND `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` IS NOT NULL ORDER BY `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` ASC LIMIT 3",
    )
    print(result) 

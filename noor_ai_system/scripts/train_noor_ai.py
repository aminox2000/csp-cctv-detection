import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from noor_ai.config import get_settings
from noor_ai.data_pipeline import DataPipeline
from noor_ai.rag import RAGStore
from noor_ai.sales_prediction import SalesPredictor


def main() -> None:
    settings = get_settings()
    pipeline = DataPipeline(settings.sales_csv, settings.images_dir, settings.documents_dir)
    sales_df = pipeline.prepare_sales()

    predictor = SalesPredictor(settings.artifacts_dir)
    metrics = predictor.train(sales_df)

    rag = RAGStore(settings.rag_index_path, settings.embedding_model, settings.top_k)
    chunks = pipeline.chunk_documents(pipeline.load_documents())
    rag.build(chunks)

    print("NOOR AI training complete")
    print(f"Sales metrics: {metrics}")
    print(f"RAG chunks indexed: {len(chunks)}")


if __name__ == "__main__":
    main()

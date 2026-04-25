from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from noor_ai.config import get_settings
from noor_ai.data_pipeline import DataPipeline
from noor_ai.fusion import NoorDecisionEngine
from noor_ai.llm import InsightLLM
from noor_ai.rag import RAGStore
from noor_ai.sales_prediction import SalesPredictor
from noor_ai.vision import ProductVisionAnalyzer


settings = get_settings()
pipeline = DataPipeline(settings.sales_csv, settings.images_dir, settings.documents_dir)
sales_predictor = SalesPredictor(settings.artifacts_dir)
rag_store = RAGStore(settings.rag_index_path, settings.embedding_model, settings.top_k)
llm = InsightLLM(settings.llm_provider, settings.openai_api_key, settings.openai_model)
decision_engine = NoorDecisionEngine(llm)
vision = ProductVisionAnalyzer(settings.yolo_model)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --noor-ink: #17201c;
            --noor-muted: #66716c;
            --noor-line: #d9e3df;
            --noor-bg: #f7faf8;
            --noor-teal: #0f8f80;
            --noor-coral: #e45d4f;
            --noor-green: #2f9e44;
            --noor-gold: #b98b12;
        }

        .stApp {
            background: var(--noor-bg);
            color: var(--noor-ink);
        }

        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid var(--noor-line);
        }

        h1, h2, h3 {
            color: var(--noor-ink);
            letter-spacing: 0;
        }

        p, label, span {
            letter-spacing: 0;
        }

        .noor-kicker {
            color: var(--noor-teal);
            font-weight: 800;
            text-transform: uppercase;
            font-size: 0.78rem;
            letter-spacing: 0;
            margin-bottom: 0.35rem;
        }

        .noor-title {
            font-size: 2.45rem;
            font-weight: 900;
            line-height: 1.06;
            margin-bottom: 0.45rem;
        }

        .noor-subtitle {
            max-width: 880px;
            color: var(--noor-muted);
            font-size: 1.02rem;
            line-height: 1.55;
            margin-bottom: 1.25rem;
        }

        .noor-band {
            background: #ffffff;
            border: 1px solid var(--noor-line);
            border-radius: 8px;
            padding: 1.05rem 1.15rem;
            margin: 0.4rem 0 1rem 0;
        }

        .noor-status {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            border: 1px solid var(--noor-line);
            border-radius: 999px;
            padding: 0.32rem 0.7rem;
            background: #ffffff;
            color: var(--noor-muted);
            font-weight: 700;
            font-size: 0.82rem;
            margin-right: 0.45rem;
            margin-bottom: 0.45rem;
        }

        .noor-dot {
            width: 0.55rem;
            height: 0.55rem;
            border-radius: 999px;
            background: var(--noor-green);
            display: inline-block;
        }

        .noor-dot.warn {
            background: var(--noor-gold);
        }

        .noor-decision {
            border-left: 5px solid var(--noor-coral);
            background: #ffffff;
            border-radius: 8px;
            padding: 1rem 1.1rem;
            margin: 0.65rem 0;
        }

        .noor-decision strong {
            color: var(--noor-ink);
        }

        .stButton > button {
            border-radius: 8px;
            border: 1px solid var(--noor-teal);
            background: var(--noor-teal);
            color: #ffffff;
            font-weight: 800;
        }

        .stButton > button:hover {
            border-color: #0b6f64;
            background: #0b6f64;
            color: #ffffff;
        }

        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--noor-line);
            border-radius: 8px;
            padding: 0.8rem 0.9rem;
            min-height: 105px;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
        }

        .stTabs [data-baseweb="tab"] {
            background: #ffffff;
            border: 1px solid var(--noor-line);
            border-radius: 8px;
            color: var(--noor-muted);
            font-weight: 800;
        }

        .stTabs [aria-selected="true"] {
            color: var(--noor-teal);
            border-color: var(--noor-teal);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_badge(label: str, ok: bool) -> str:
    dot_class = "noor-dot" if ok else "noor-dot warn"
    return f'<span class="noor-status"><span class="{dot_class}"></span>{label}</span>'


def render_header(model_loaded: bool, rag_loaded: bool) -> None:
    st.markdown('<div class="noor-kicker">Retail decision intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="noor-title">NOOR AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="noor-subtitle">Predisez les ventes, analysez la visibilite produit, interrogez vos documents et transformez ces signaux en decision commerciale actionnable.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        status_badge("Modele ventes charge" if model_loaded else "Modele a entrainer", model_loaded)
        + status_badge("RAG indexe" if rag_loaded else "RAG a indexer", rag_loaded)
        + status_badge("YOLOv8 actif" if vision.model is not None else "Vision fallback", True),
        unsafe_allow_html=True,
    )


def render_decision(decision: Dict[str, Any]) -> None:
    summary = decision.get("prediction_summary", {})
    st.markdown(
        f"""
        <div class="noor-decision">
            <strong>Action:</strong> {decision.get("action", "n/a")}<br>
            <strong>Score:</strong> {decision.get("decision_score", 0):.2f}<br>
            <strong>Prediction moyenne:</strong> {summary.get("mean_prediction", 0):.2f}<br>
            <strong>Insight:</strong> {decision.get("llm_explanation", "")}
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_sales_preview() -> pd.DataFrame:
    try:
        return pipeline.clean_sales(pipeline.load_sales())
    except Exception:
        return pd.DataFrame()


def main() -> None:
    st.set_page_config(page_title="NOOR AI", layout="wide", page_icon="NOOR")
    inject_css()

    with st.sidebar:
        st.header("NOOR AI")
        st.write("Controle du pipeline")
        train_clicked = st.button("Entrainer et indexer", type="primary")
        st.caption(f"CSV: {settings.sales_csv}")
        st.caption(f"Artefacts: {settings.artifacts_dir}")

    if train_clicked:
        with st.spinner("Entrainement ML et indexation RAG..."):
            sales_df = pipeline.prepare_sales()
            metrics = sales_predictor.train(sales_df)
            chunks = pipeline.chunk_documents(pipeline.load_documents())
            rag_store.build(chunks)
        st.success(f"Pipeline pret. RMSE={metrics.get('rmse', 0):.3f}, chunks RAG={len(chunks)}")
    else:
        sales_predictor.load()
        rag_store.load()

    render_header(model_loaded=sales_predictor.pipeline is not None, rag_loaded=bool(rag_store.documents))

    preview_df = load_sales_preview()
    metrics_cols = st.columns(4)
    metrics_cols[0].metric("RMSE", f"{sales_predictor.metrics.get('rmse', 0):.3f}")
    metrics_cols[1].metric("MAE", f"{sales_predictor.metrics.get('mae', 0):.3f}")
    metrics_cols[2].metric("Documents RAG", len(rag_store.documents))
    metrics_cols[3].metric("Lignes ventes", len(preview_df))

    if not preview_df.empty:
        st.markdown('<div class="noor-band">', unsafe_allow_html=True)
        st.subheader("Signal ventes")
        daily_sales = preview_df.groupby("date", as_index=False)["ventes"].sum().sort_values("date")
        st.line_chart(daily_sales, x="date", y="ventes", use_container_width=True)
        with st.expander("Apercu des donnees"):
            st.dataframe(preview_df.tail(40), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    tab_predict, tab_image, tab_ask = st.tabs(["Prediction", "Image produit", "Question RAG"])

    with tab_predict:
        st.subheader("Prediction ventes")
        with st.container(border=True):
            col1, col2, col3 = st.columns(3)
            record = {
                "date": str(col1.date_input("Date")),
                "produit": col1.text_input("Produit", "Produit_A"),
                "region": col1.text_input("Region", "Nord"),
                "prix": col2.number_input("Prix", min_value=0.0, value=19.99),
                "promotions": col2.number_input("Promotions", min_value=0.0, value=0.0),
                "stock": col2.number_input("Stock", min_value=0.0, value=120.0),
            }
            predict_clicked = col3.button("Predire", use_container_width=True)
            col3.caption("La decision combine prevision, contexte et regles business.")

        if predict_clicked:
            try:
                predictions = sales_predictor.predict(pd.DataFrame([record])).astype(float).tolist()
                decision = decision_engine.combine(predictions=predictions, rag_context=rag_store.retrieve(f"{record['produit']} {record['region']} promotion stock", 3))
                st.metric("Prediction ventes", f"{predictions[0]:.2f}")
                render_decision(decision)
            except Exception as exc:
                st.error(f"Prediction impossible: {exc}")

    with tab_image:
        st.subheader("Analyse visuelle")
        uploaded = st.file_uploader("Image produit", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            target = settings.artifacts_dir / f"uploaded_{Path(uploaded.name).name}"
            target.write_bytes(uploaded.getvalue())
            try:
                result = vision.analyze(target)
                decision = decision_engine.combine(cv_features=result["features"])
                col_img, col_result = st.columns([1.15, 1])
                col_img.image(str(target), use_container_width=True)
                with col_result:
                    st.metric("Produits detectes", result["features"].get("product_count", 0))
                    st.metric("Couverture rayon", f"{result['features'].get('shelf_coverage', 0):.2f}")
                    st.write("Recommandations")
                    for recommendation in vision.recommendations(result["features"]):
                        st.write(f"- {recommendation}")
                render_decision(decision)
                with st.expander("Details vision"):
                    st.json(result)
            except Exception as exc:
                st.error(f"Analyse image impossible: {exc}")

    with tab_ask:
        st.subheader("Assistant documentaire")
        question = st.text_input("Question", "Pourquoi les ventes baissent-elles dans une region ?")
        if st.button("Demander"):
            try:
                sources: List[Dict[str, Any]] = rag_store.retrieve(question)
                answer = llm.answer(question, sources)
                decision = decision_engine.combine(rag_context=sources)
                st.markdown('<div class="noor-band">', unsafe_allow_html=True)
                st.write(answer)
                st.markdown("</div>", unsafe_allow_html=True)
                render_decision(decision)
                if sources:
                    st.dataframe(pd.DataFrame(sources), use_container_width=True)
                else:
                    st.info("Aucun document trouve. Ajoutez des fichiers dans data/documents puis cliquez sur Entrainer et indexer.")
            except Exception as exc:
                st.error(f"Question impossible: {exc}")


if __name__ == "__main__":
    main()

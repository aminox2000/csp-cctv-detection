from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sales_forecasting_system import SalesPredictorSystem


st.set_page_config(
    page_title="Prediction des ventes",
    page_icon="📈",
    layout="wide",
)


APP_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = APP_DIR / "sales_data.csv"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "sales_forecasting_uploads"


def save_uploaded_file(uploaded_file) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    target_path = UPLOAD_DIR / safe_name
    target_path.write_bytes(uploaded_file.getvalue())
    return target_path


def run_system(csv_path: Path):
    system = SalesPredictorSystem(str(csv_path))
    results = system.run_pipeline(output_dir=str(APP_DIR / "outputs"))
    return system, results


def metric_row(results: dict) -> None:
    col1, col2, col3 = st.columns(3)
    col1.metric("Meilleur modele", results["best_model"])
    col2.metric("MAE", f"{results['best_mae']:.3f}")
    col3.metric("RMSE", f"{results['best_rmse']:.3f}")


def plot_missing_values(df: pd.DataFrame) -> None:
    missing = df.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(missing.index, missing.values, color="#d95f02")
    ax.set_title("Valeurs manquantes par colonne")
    ax.set_ylabel("Nombre de valeurs manquantes")
    ax.tick_params(axis="x", rotation=30)
    st.pyplot(fig)
    plt.close(fig)


def plot_sales_over_time(df: pd.DataFrame) -> None:
    ts = df.groupby("date")["ventes"].sum().sort_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ts.index, ts.values, color="#1b9e77", linewidth=2)
    ax.set_title("Evolution des ventes dans le temps")
    ax.set_xlabel("Date")
    ax.set_ylabel("Ventes")
    st.pyplot(fig)
    plt.close(fig)


def plot_sales_by_category(df: pd.DataFrame, column: str, title: str) -> None:
    grouped = df.groupby(column)["ventes"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(grouped.index.astype(str), grouped.values, color="#4c78a8")
    ax.set_title(title)
    ax.set_ylabel("Ventes totales")
    ax.tick_params(axis="x", rotation=25)
    st.pyplot(fig)
    plt.close(fig)


def plot_target_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["ventes"], bins=30, color="#7570b3", edgecolor="white")
    ax.set_title("Distribution de la target 'ventes'")
    ax.set_xlabel("Ventes")
    ax.set_ylabel("Frequence")
    st.pyplot(fig)
    plt.close(fig)


def plot_model_comparison(comparison_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].bar(comparison_df["modele"], comparison_df["MAE"], color="#4c78a8")
    axes[0].set_title("Comparaison MAE")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(comparison_df["modele"], comparison_df["RMSE"], color="#f58518")
    axes[1].set_title("Comparaison RMSE")
    axes[1].tick_params(axis="x", rotation=20)
    st.pyplot(fig)
    plt.close(fig)


def plot_predictions(best_result) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(best_result.y_true, label="Reel", linewidth=2)
    ax.plot(best_result.y_pred, label="Predit", linewidth=2)
    ax.set_title(f"Reel vs predit - {best_result.name}")
    ax.set_xlabel("Observations test")
    ax.set_ylabel("Ventes")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def plot_residuals(best_result) -> None:
    residuals = best_result.y_true - best_result.y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].hist(residuals, bins=30, color="#e45756", edgecolor="white")
    axes[0].set_title("Distribution des residus")
    axes[0].set_xlabel("Erreur")

    axes[1].scatter(best_result.y_true, best_result.y_pred, alpha=0.6, color="#72b7b2")
    min_val = min(np.min(best_result.y_true), np.min(best_result.y_pred))
    max_val = max(np.max(best_result.y_true), np.max(best_result.y_pred))
    axes[1].plot([min_val, max_val], [min_val, max_val], linestyle="--", color="black")
    axes[1].set_title("Reel vs predit")
    axes[1].set_xlabel("Reel")
    axes[1].set_ylabel("Predit")

    st.pyplot(fig)
    plt.close(fig)


def prediction_form(system: SalesPredictorSystem) -> None:
    st.subheader("Predire de nouvelles donnees")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        date_value = col1.date_input("Date")
        product_value = col1.text_input("Produit", value="Produit_A")
        region_value = col1.text_input("Region", value="Nord")

        price_value = col2.number_input("Prix", min_value=0.0, value=19.99, step=0.1)
        promo_value = col2.number_input("Promotions", min_value=0.0, value=0.0, step=1.0)
        stock_value = col2.number_input("Stock", min_value=0.0, value=120.0, step=1.0)

        st.caption("Ajoutez une ligne de prediction simple depuis l'interface.")
        submitted = st.form_submit_button("Predire")

    if submitted:
        new_row = pd.DataFrame(
            [
                {
                    "date": pd.to_datetime(date_value),
                    "produit": product_value,
                    "prix": price_value,
                    "promotions": promo_value,
                    "stock": stock_value,
                    "region": region_value,
                }
            ]
        )
        prediction = system.predict_new_data(new_row)[0]
        st.success(f"Prediction des ventes: {prediction:.3f}")
        st.dataframe(new_row.assign(prediction_ventes=[prediction]), use_container_width=True)


def main() -> None:
    st.title("Systeme intelligent de prediction des ventes")
    st.write(
        "Cette interface Streamlit permet de charger des donnees historiques, "
        "d'entrainer plusieurs modeles, de comparer leurs performances et "
        "de visualiser les predictions."
    )

    with st.sidebar:
        st.header("Source des donnees")
        uploaded_file = st.file_uploader("Importer un fichier CSV", type=["csv"])
        use_default = st.button("Utiliser le fichier local de demonstration")
        run_button = st.button("Lancer l'analyse", type="primary")

        st.markdown("Colonnes attendues :")
        st.code("date, produit, prix, promotions, stock, region, ventes")

    selected_csv = None
    if uploaded_file is not None:
        selected_csv = save_uploaded_file(uploaded_file)
    elif use_default and DEFAULT_CSV.exists():
        selected_csv = DEFAULT_CSV
        st.session_state["selected_csv"] = str(selected_csv)
    elif "selected_csv" in st.session_state:
        selected_csv = Path(st.session_state["selected_csv"])
    elif DEFAULT_CSV.exists():
        selected_csv = DEFAULT_CSV

    if selected_csv is not None:
        st.info(f"Fichier selectionne: {selected_csv}")
        st.session_state["selected_csv"] = str(selected_csv)

    if run_button:
        if selected_csv is None:
            st.error("Selectionnez ou importez un fichier CSV avant de lancer l'analyse.")
        else:
            with st.spinner("Execution du pipeline en cours..."):
                system, results = run_system(selected_csv)
                st.session_state["system"] = system
                st.session_state["results"] = results

    if "system" not in st.session_state or "results" not in st.session_state:
        st.warning("Chargez un fichier puis cliquez sur 'Lancer l'analyse' pour afficher les graphes.")
        return

    system = st.session_state["system"]
    results = st.session_state["results"]
    comparison_df = results["comparison"]

    metric_row(results)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Apercu", "Qualite des donnees", "Modeles et performance", "Prediction"]
    )

    with tab1:
        st.subheader("Apercu des donnees")
        st.dataframe(system.raw_data.head(20), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            plot_sales_over_time(system.raw_data)
        with col2:
            plot_target_distribution(system.raw_data)

        col3, col4 = st.columns(2)
        with col3:
            plot_sales_by_category(system.raw_data, "produit", "Ventes par produit")
        with col4:
            plot_sales_by_category(system.raw_data, "region", "Ventes par region")

    with tab2:
        st.subheader("Diagnostic qualite des donnees")
        plot_missing_values(system.raw_data)

        col1, col2 = st.columns(2)
        with col1:
            st.write("Statistiques descriptives")
            st.dataframe(system.raw_data.describe(include="all"), use_container_width=True)
        with col2:
            st.write("Donnees nettoyees")
            st.dataframe(system.cleaned_data.head(20), use_container_width=True)

    with tab3:
        st.subheader("Comparaison des modeles")
        st.dataframe(comparison_df, use_container_width=True)
        plot_model_comparison(comparison_df)
        plot_predictions(system.best_result)
        plot_residuals(system.best_result)

    with tab4:
        prediction_form(system)

        st.subheader("Fichiers generes")
        generated_files = results["generated_files"]
        for label, path in generated_files.items():
            st.write(f"- `{label}` : `{path}`")


if __name__ == "__main__":
    main()

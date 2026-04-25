# Systeme intelligent de prediction des ventes

Application de data science et machine learning pour predire les ventes a partir de donnees historiques.

## Fonctionnalites

- chargement d'un fichier CSV
- nettoyage des donnees
- feature engineering temporel
- comparaison de plusieurs modeles
- selection automatique du meilleur modele
- visualisations dans une interface Streamlit
- prediction sur de nouvelles donnees

## Colonnes attendues

Le fichier CSV doit contenir :

- `date`
- `produit`
- `prix`
- `promotions`
- `stock`
- `region`
- `ventes`

## Lancement local

```powershell
& "C:\Users\hp\AppData\Local\Programs\Python\Python312\python.exe" -m streamlit run streamlit_sales_app.py
```

## Deploiement Streamlit Community Cloud

Le dossier recommande pour le deploiement est :

- `streamlit_deploy/streamlit_app.py`

Dependances de deploiement :

- `streamlit_deploy/requirements.txt`

## Structure utile

- `streamlit_sales_app.py` : interface Streamlit principale
- `sales_forecasting_system.py` : pipeline de prediction
- `streamlit_deploy/` : fichiers dedies au deploiement

## Notes

- Les fichiers temporaires et sorties locales sont ignores par Git via `.gitignore`
- L'application peut utiliser `sales_data.csv` comme jeu de demonstration

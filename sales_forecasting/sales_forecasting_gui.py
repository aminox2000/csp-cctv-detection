from pathlib import Path
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from sales_forecasting_system import SalesPredictorSystem

try:
    from PIL import Image, ImageTk

    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False


class SalesForecastingGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Systeme intelligent de prediction des ventes")
        self.root.geometry("1400x900")
        self.root.minsize(1100, 760)

        self.csv_path = tk.StringVar(value=str(Path("sales_data.csv").resolve()))
        self.output_dir = Path("outputs").resolve()
        self.image_refs = []
        self.current_system = None

        self.pred_date = tk.StringVar(value="2026-05-01")
        self.pred_product = tk.StringVar(value="Produit_A")
        self.pred_price = tk.StringVar(value="19.99")
        self.pred_promo = tk.StringVar(value="0")
        self.pred_stock = tk.StringVar(value="120")
        self.pred_region = tk.StringVar(value="Nord")

        self._build_layout()

    def _build_layout(self) -> None:
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        header = ttk.Label(
            main,
            text="Interface graphique - Prediction des ventes",
            font=("Segoe UI", 18, "bold"),
        )
        header.pack(anchor="w", pady=(0, 10))

        controls = ttk.LabelFrame(main, text="Configuration", padding=12)
        controls.pack(fill="x", pady=(0, 10))

        ttk.Label(controls, text="Fichier CSV :").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(controls, textvariable=self.csv_path, width=95).grid(
            row=0, column=1, sticky="ew", padx=(0, 8)
        )
        ttk.Button(controls, text="Parcourir", command=self.browse_file).grid(row=0, column=2, padx=(0, 8))
        ttk.Button(controls, text="Executer le systeme", command=self.run_pipeline).grid(row=0, column=3)
        controls.columnconfigure(1, weight=1)

        summary_frame = ttk.LabelFrame(main, text="Resume du modele", padding=12)
        summary_frame.pack(fill="x", pady=(0, 10))

        self.summary_text = tk.Text(summary_frame, height=8, wrap="word", font=("Consolas", 10))
        self.summary_text.pack(fill="x")
        self.summary_text.insert(
            "1.0",
            "Selectionnez un fichier CSV puis lancez l'analyse.\n"
            "Colonnes attendues: date, produit, prix, promotions, stock, region, ventes",
        )
        self.summary_text.config(state="disabled")

        prediction_frame = ttk.LabelFrame(main, text="Prediction d'une nouvelle ligne", padding=12)
        prediction_frame.pack(fill="x", pady=(0, 10))

        fields = [
            ("Date", self.pred_date),
            ("Produit", self.pred_product),
            ("Prix", self.pred_price),
            ("Promotions", self.pred_promo),
            ("Stock", self.pred_stock),
            ("Region", self.pred_region),
        ]

        for idx, (label, variable) in enumerate(fields):
            ttk.Label(prediction_frame, text=label).grid(row=0, column=idx * 2, sticky="w", padx=(0, 6))
            ttk.Entry(prediction_frame, textvariable=variable, width=14).grid(
                row=0, column=idx * 2 + 1, sticky="w", padx=(0, 12)
            )

        ttk.Button(
            prediction_frame,
            text="Predire cette ligne",
            command=self.predict_single_row,
        ).grid(row=0, column=len(fields) * 2, sticky="e")

        notebook = ttk.Notebook(main)
        notebook.pack(fill="both", expand=True)

        self.log_tab = ttk.Frame(notebook, padding=10)
        self.images_tab = ttk.Frame(notebook, padding=10)
        notebook.add(self.log_tab, text="Journal")
        notebook.add(self.images_tab, text="Visualisations")

        self.log_text = tk.Text(self.log_tab, wrap="word", font=("Consolas", 10))
        self.log_text.pack(fill="both", expand=True)

        self.images_canvas = tk.Canvas(self.images_tab, highlightthickness=0)
        self.images_scroll = ttk.Scrollbar(self.images_tab, orient="vertical", command=self.images_canvas.yview)
        self.images_container = ttk.Frame(self.images_canvas)
        self.images_container.bind(
            "<Configure>",
            lambda _: self.images_canvas.configure(scrollregion=self.images_canvas.bbox("all")),
        )
        self.images_canvas.create_window((0, 0), window=self.images_container, anchor="nw")
        self.images_canvas.configure(yscrollcommand=self.images_scroll.set)
        self.images_canvas.pack(side="left", fill="both", expand=True)
        self.images_scroll.pack(side="right", fill="y")

    def browse_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Selectionner un fichier CSV",
            filetypes=[("CSV", "*.csv"), ("Tous les fichiers", "*.*")],
        )
        if file_path:
            self.csv_path.set(file_path)

    def run_pipeline(self) -> None:
        csv_file = Path(self.csv_path.get().strip())
        if not csv_file.exists():
            messagebox.showerror("Fichier introuvable", f"Le fichier suivant est introuvable:\n{csv_file}")
            return

        self._set_summary("Execution en cours...")
        self._set_log(f"Lancement du pipeline sur:\n{csv_file}\n")
        self.root.update_idletasks()

        try:
            system = SalesPredictorSystem(str(csv_file))
            results = system.run_pipeline(output_dir=str(self.output_dir))
            self.current_system = system
            self._render_summary(results)
            self._append_log("Execution terminee avec succes.\n")
            self._append_log(f"Dossier de sortie: {results['output_dir']}\n")
            self._append_log("\nTableau de comparaison:\n")
            self._append_log(results["comparison"].to_string(index=False) + "\n")
            self._display_images(results["generated_files"])
        except Exception as exc:
            self._append_log("\nErreur:\n")
            self._append_log(traceback.format_exc())
            messagebox.showerror("Erreur d'execution", str(exc))

    def predict_single_row(self) -> None:
        if self.current_system is None:
            messagebox.showwarning(
                "Modele indisponible",
                "Lancez d'abord le systeme pour entrainer et selectionner le meilleur modele.",
            )
            return

        try:
            row = {
                "date": self.pred_date.get().strip(),
                "produit": self.pred_product.get().strip(),
                "prix": float(self.pred_price.get().strip()),
                "promotions": float(self.pred_promo.get().strip()),
                "stock": float(self.pred_stock.get().strip()),
                "region": self.pred_region.get().strip(),
            }
            prediction = self.current_system.predict_new_data(pd.DataFrame([row]))[0]
            self._append_log(
                "\nPrediction manuelle:\n"
                f"{row}\n"
                f"Prediction ventes = {prediction:.3f}\n"
            )
            messagebox.showinfo("Prediction", f"Ventes predites: {prediction:.3f}")
        except Exception as exc:
            self._append_log("\nErreur de prediction:\n")
            self._append_log(traceback.format_exc())
            messagebox.showerror("Erreur de prediction", str(exc))

    def _render_summary(self, results: dict) -> None:
        lines = [
            f"Meilleur modele : {results['best_model']}",
            f"MAE : {results['best_mae']:.3f}",
            f"RMSE : {results['best_rmse']:.3f}",
            f"Dossier de sortie : {results['output_dir']}",
            "",
            "Modeles compares :",
        ]
        for _, row in results["comparison"].iterrows():
            lines.append(
                f"- {row['modele']}: MAE={row['MAE']:.3f}, RMSE={row['RMSE']:.3f}"
            )
        self._set_summary("\n".join(lines))

    def _display_images(self, generated_files: dict) -> None:
        for widget in self.images_container.winfo_children():
            widget.destroy()
        self.image_refs.clear()

        title_map = {
            "system_overview": "Vue d'ensemble du systeme",
            "model_comparison": "Comparaison des modeles",
            "predictions_vs_actual": "Predictions vs reel",
        }

        if not PIL_AVAILABLE:
            ttk.Label(
                self.images_container,
                text="Pillow n'est pas installe. Les images ont ete generees mais ne peuvent pas etre affichees dans l'interface.",
                wraplength=900,
            ).pack(anchor="w", pady=8)
            return

        for key in ["system_overview", "model_comparison", "predictions_vs_actual"]:
            image_path = Path(generated_files[key])
            if not image_path.exists():
                continue

            ttk.Label(
                self.images_container,
                text=title_map[key],
                font=("Segoe UI", 13, "bold"),
            ).pack(anchor="w", pady=(10, 6))

            image = Image.open(image_path)
            image.thumbnail((1150, 500))
            photo = ImageTk.PhotoImage(image)
            self.image_refs.append(photo)
            ttk.Label(self.images_container, image=photo).pack(anchor="w", pady=(0, 10))

    def _set_summary(self, text: str) -> None:
        self.summary_text.config(state="normal")
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert("1.0", text)
        self.summary_text.config(state="disabled")

    def _set_log(self, text: str) -> None:
        self.log_text.delete("1.0", tk.END)
        self.log_text.insert("1.0", text)

    def _append_log(self, text: str) -> None:
        self.log_text.insert(tk.END, text)
        self.log_text.see(tk.END)


def main() -> None:
    root = tk.Tk()
    style = ttk.Style()
    if "vista" in style.theme_names():
        style.theme_use("vista")
    app = SalesForecastingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

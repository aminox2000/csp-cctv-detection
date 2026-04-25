const state = {
  file: null,
  analysis: null,
  charts: {},
};

const API_BASE =
  window.location.hostname === "localhost" && window.location.port === "3000"
    ? "http://localhost:8010"
    : "";

const elements = {
  fileInput: document.getElementById("csvFile"),
  fileName: document.getElementById("fileName"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  statusBox: document.getElementById("statusBox"),
  metricsGrid: document.getElementById("metricsGrid"),
  missingValuesTable: document.getElementById("missingValuesTable"),
  targetStatsTable: document.getElementById("targetStatsTable"),
  comparisonTable: document.getElementById("comparisonTable"),
  predictionForm: document.getElementById("predictionForm"),
  predictionResult: document.getElementById("predictionResult"),
};

const chartDefaults = {
  maintainAspectRatio: false,
  responsive: true,
  plugins: {
    legend: {
      labels: {
        font: { family: "Space Grotesk" },
      },
    },
  },
  scales: {
    x: {
      ticks: { color: "#6f675f" },
      grid: { color: "rgba(29,26,22,0.06)" },
    },
    y: {
      ticks: { color: "#6f675f" },
      grid: { color: "rgba(29,26,22,0.06)" },
    },
  },
};

function setStatus(message, tone = "idle") {
  elements.statusBox.className = `status-box ${tone}`;
  elements.statusBox.textContent = message;
}

function setPredictionStatus(message, tone = "idle") {
  elements.predictionResult.className = `status-box ${tone}`;
  elements.predictionResult.textContent = message;
}

function createTable(rows) {
  if (!rows.length) return "<p>Aucune donnée.</p>";
  const headers = Object.keys(rows[0]);
  const thead = `<thead><tr>${headers.map((header) => `<th>${header}</th>`).join("")}</tr></thead>`;
  const tbody = rows
    .map((row) => `<tr>${headers.map((header) => `<td>${row[header]}</td>`).join("")}</tr>`)
    .join("");
  return `<table>${thead}<tbody>${tbody}</tbody></table>`;
}

function updateMetrics(summary) {
  elements.metricsGrid.innerHTML = `
    <article class="metric-card"><span>Meilleur modèle</span><strong>${summary.best_model}</strong></article>
    <article class="metric-card"><span>MAE</span><strong>${summary.best_mae}</strong></article>
    <article class="metric-card"><span>RMSE</span><strong>${summary.best_rmse}</strong></article>
    <article class="metric-card"><span>Période</span><strong>${summary.date_min} → ${summary.date_max}</strong></article>
  `;
}

function renderTables(result) {
  const missingRows = Object.entries(result.missing_values).map(([colonne, valeur]) => ({
    colonne,
    manquants: valeur,
  }));

  const targetRows = Object.entries(result.target_stats).map(([metrique, valeur]) => ({
    metrique,
    valeur,
  }));

  elements.missingValuesTable.innerHTML = createTable(missingRows);
  elements.targetStatsTable.innerHTML = createTable(targetRows);
  elements.comparisonTable.innerHTML = createTable(result.model_comparison);
}

function destroyChart(id) {
  if (state.charts[id]) {
    state.charts[id].destroy();
  }
}

function renderChart(id, config) {
  destroyChart(id);
  const ctx = document.getElementById(id).getContext("2d");
  state.charts[id] = new Chart(ctx, config);
}

function renderCharts(result) {
  const charts = result.charts;
  const comparisonLabels = result.model_comparison.map((row) => row.modele);
  const comparisonMae = result.model_comparison.map((row) => row.MAE);
  const comparisonRmse = result.model_comparison.map((row) => row.RMSE);

  renderChart("salesOverTimeChart", {
    type: "line",
    data: {
      labels: charts.sales_over_time.labels,
      datasets: [
        {
          label: "Ventes dans le temps",
          data: charts.sales_over_time.values,
          borderColor: "#0e7c7b",
          backgroundColor: "rgba(14,124,123,0.12)",
          fill: true,
          tension: 0.25,
        },
      ],
    },
    options: chartDefaults,
  });

  renderChart("salesByProductChart", {
    type: "bar",
    data: {
      labels: charts.sales_by_product.labels,
      datasets: [{ label: "Ventes", data: charts.sales_by_product.values, backgroundColor: "#d94f2b" }],
    },
    options: chartDefaults,
  });

  renderChart("salesByRegionChart", {
    type: "doughnut",
    data: {
      labels: charts.sales_by_region.labels,
      datasets: [
        {
          label: "Ventes",
          data: charts.sales_by_region.values,
          backgroundColor: ["#0e7c7b", "#d94f2b", "#e9b44c", "#6a4c93", "#457b9d"],
        },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  renderChart("modelComparisonChart", {
    type: "bar",
    data: {
      labels: comparisonLabels,
      datasets: [
        { label: "MAE", data: comparisonMae, backgroundColor: "#0e7c7b" },
        { label: "RMSE", data: comparisonRmse, backgroundColor: "#d94f2b" },
      ],
    },
    options: chartDefaults,
  });

  renderChart("predictionChart", {
    type: "line",
    data: {
      labels: charts.actual_vs_predicted.labels,
      datasets: [
        {
          label: "Réel",
          data: charts.actual_vs_predicted.actual,
          borderColor: "#1d3557",
          tension: 0.2,
        },
        {
          label: "Prédit",
          data: charts.actual_vs_predicted.predicted,
          borderColor: "#d94f2b",
          tension: 0.2,
        },
      ],
    },
    options: chartDefaults,
  });

  renderChart("residualsChart", {
    type: "bar",
    data: {
      labels: charts.residuals.map((_, index) => index + 1),
      datasets: [
        {
          label: "Résidus",
          data: charts.residuals,
          backgroundColor: "rgba(106,76,147,0.75)",
        },
      ],
    },
    options: chartDefaults,
  });
}

async function analyzeFile() {
  if (!state.file) {
    setStatus("Choisissez un fichier CSV avant de lancer l’analyse.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("file", state.file);
  setStatus("Analyse en cours… Le pipeline ML tourne sur l’API Python.", "loading");

  try {
    const response = await fetch(`${API_BASE}/api/analyze`, {
      method: "POST",
      body: formData,
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || "Erreur lors de l'analyse.");
    }

    state.analysis = result;
    updateMetrics(result.summary);
    renderTables(result);
    renderCharts(result);
    setStatus("Analyse terminée. Les graphes et tableaux sont à jour.", "success");
  } catch (error) {
    setStatus(error.message, "error");
  }
}

async function predictRow(event) {
  event.preventDefault();

  if (!state.file) {
    setPredictionStatus("Chargez d’abord un CSV pour pouvoir prédire.", "error");
    return;
  }

  const payload = {
    date: document.getElementById("predDate").value,
    produit: document.getElementById("predProduit").value,
    prix: Number(document.getElementById("predPrix").value),
    promotions: Number(document.getElementById("predPromotions").value),
    stock: Number(document.getElementById("predStock").value),
    region: document.getElementById("predRegion").value,
  };

  const formData = new FormData();
  formData.append("file", state.file);
  formData.append("payload", JSON.stringify(payload));
  setPredictionStatus("Calcul de la prédiction…", "loading");

  try {
    const response = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      body: formData,
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || "Erreur lors de la prediction.");
    }

    setPredictionStatus(
      `Modèle ${result.best_model} · ventes prédites = ${result.prediction}`,
      "success",
    );
  } catch (error) {
    setPredictionStatus(error.message, "error");
  }
}

elements.fileInput.addEventListener("change", (event) => {
  const [file] = event.target.files;
  state.file = file || null;
  elements.fileName.textContent = state.file ? state.file.name : "Aucun fichier sélectionné";
  setStatus(state.file ? "Fichier prêt. Lancez l’analyse." : "En attente d’un fichier CSV.");
});

elements.analyzeBtn.addEventListener("click", analyzeFile);
elements.predictionForm.addEventListener("submit", predictRow);

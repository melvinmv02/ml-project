/* ═══════════════════════════════════════════════════════════════
   ML Prediction Dashboard — script.js
   Async API calls, dynamic form handling, animated results
═══════════════════════════════════════════════════════════════ */

"use strict";

const API_BASE = "";  // Same origin (Flask serves both)

/**
 * Collect all named form inputs into a plain object.
 */
function collectFormData(form) {
  const data = {};
  const elements = form.querySelectorAll("input[name], select[name]");
  elements.forEach(el => {
    const val = el.value.trim();
    data[el.name] = isNaN(val) || val === "" ? val : Number(val);
  });
  return data;
}

/**
 * Show loading state on a button.
 */
function setLoading(btn, loading) {
  if (loading) btn.classList.add("loading");
  else btn.classList.remove("loading");
  btn.disabled = loading;
}

/**
 * Render result into the result box.
 * @param {string} boxId  - Element ID of the result box
 * @param {object} result - API response object
 * @param {string} model  - Model key (slr, llr, knn, svm, mlr, plr)
 */
function showResult(boxId, result, model) {
  const box = document.getElementById(boxId);
  box.className = "result-box show";

  if (!result.success) {
    box.classList.add("error");
    box.innerHTML = `<span>⚠ Error: ${result.error}</span>`;
    return;
  }

  // Determine colour class based on model & prediction
  const positiveModels = ["llr", "knn", "svm"];
  const isPositiveRisk =
    positiveModels.includes(model) && result.prediction === 1;

  box.classList.add(isPositiveRisk ? "positive" : "success");

  const icon  = isPositiveRisk ? "⚠️" : "✅";
  const label = result.label || `Result: ${result.prediction}`;
  box.innerHTML = `
    <div class="result-value">${icon} ${label}</div>
  `;
}

/**
 * Main prediction function — called from each form's onsubmit.
 * @param {Event}  e     - Submit event
 * @param {string} model - Model key (slr, llr, knn, svm, mlr, plr)
 */
async function predict(e, model) {
  e.preventDefault();

  const form    = e.target;
  const btn     = form.querySelector(".btn-predict");
  const resultId = `result-${model}`;
  const resultBox = document.getElementById(resultId);

  // Reset result box
  resultBox.className = "result-box";
  resultBox.innerHTML = "";

  setLoading(btn, true);

  try {
    const payload = collectFormData(form);
    const resp = await fetch(`${API_BASE}/api/predict/${model}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await resp.json();
    showResult(resultId, data, model);

    // Smooth scroll to result within the card
    resultBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    showResult(resultId, { success: false, error: "Could not reach the server. Is Flask running?" }, model);
  } finally {
    setLoading(btn, false);
  }
}

/* ── On DOM Ready ─────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", () => {
  // Stagger card entrance animation
  const cards = document.querySelectorAll(".card");
  cards.forEach((card, i) => {
    card.style.opacity = "0";
    card.style.transform = "translateY(24px)";
    setTimeout(() => {
      card.style.transition = "opacity 0.5s ease, transform 0.5s ease";
      card.style.opacity   = "1";
      card.style.transform = "translateY(0)";
    }, 80 + i * 80);
  });
});

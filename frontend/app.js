const API_BASE = window.location.origin.includes("5500") || window.location.protocol === "file:"
  ? "http://localhost:8000"
  : "";

const $ = (id) => document.getElementById(id);

function scoreColor(score) {
  if (score >= 65) return "var(--green)";
  if (score >= 40) return "var(--yellow)";
  return "var(--red)";
}

async function analyze() {
  const idea = $("idea").value.trim();
  if (idea.length < 10) {
    $("status").textContent = "Idea must be at least 10 characters.";
    return;
  }

  $("analyzeBtn").disabled = true;
  $("status").textContent = "Analyzing…";

  const headers = { "Content-Type": "application/json" };
  const apiKey = $("apiKey").value.trim();
  if (apiKey) headers["X-API-Key"] = apiKey;

  try {
    const res = await fetch(`${API_BASE}/analyze-idea`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        idea,
        category: $("category").value || null,
        use_cache: true,
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || res.statusText);
    }

    const data = await res.json();
    render(data);
    $("status").textContent = `Done in ${data.processing_time_seconds}s${data.cache_hit ? " (cached)" : ""}`;
  } catch (e) {
    $("status").textContent = `Error: ${e.message}`;
  } finally {
    $("analyzeBtn").disabled = false;
  }
}

function render(data) {
  $("results").classList.remove("hidden");
  const ring = $("scoreRing");
  ring.textContent = `${data.viability_score.toFixed(0)}%`;
  ring.style.borderColor = scoreColor(data.viability_score);

  $("viabilityLabel").textContent = data.viability_label;
  $("meta").textContent = `${data.category} · ${data.market_saturation_label} saturation · trend ${data.trend_score}`;

  $("sentiment").textContent = JSON.stringify(data.sentiment, null, 2);
  $("market").textContent = `Saturation: ${data.market_saturation}%\nSignals: ${data.market_signals.length}`;
  $("keywords").innerHTML = [...data.top_keywords, ...data.semantic_keywords]
    .slice(0, 12)
    .map((k) => `<li>${k.keyword} (${k.score})</li>`)
    .join("");
  $("topics").innerHTML = (data.topics || []).map((t) => `<li>${t}</li>`).join("") || "<li>—</li>";
  $("predictions").textContent = data.predictions
    .map((p) => `${p.model_name}: ${p.viability_score}% (${p.label})`)
    .join("\n");
  $("insights").innerHTML = data.insights.map((i) => `<li><strong>${i.type}</strong> ${i.message}</li>`).join("");
  $("suggestions").innerHTML = data.suggestions.map((s) => `<li>${s}</li>`).join("");
}

$("analyzeBtn").addEventListener("click", analyze);

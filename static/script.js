(function () {
  const NUTRIENT_KEYS = ["N", "P", "K"];
  const CLIMATE_KEYS = ["temperature", "humidity", "ph", "rainfall"];
  const ALL_KEYS = [...NUTRIENT_KEYS, ...CLIMATE_KEYS];

  const CLIMATE_UNITS = { temperature: "\u00b0C", humidity: "%", ph: "", rainfall: "mm" };

  const sliders = {};
  const numbers = {};
  ALL_KEYS.forEach((key) => {
    sliders[key] = document.getElementById(key);
    numbers[key] = document.getElementById(key + "-val");
  });

  const bands = {
    N: document.getElementById("band-N"),
    P: document.getElementById("band-P"),
    K: document.getElementById("band-K"),
  };

  const climateChips = {};
  CLIMATE_KEYS.forEach((key) => {
    climateChips[key] = document.getElementById("chip-" + key);
  });

  const analyzeBtn = document.getElementById("analyze-btn");
  const emptyState = document.getElementById("result-empty");
  const resultContent = document.getElementById("result-content");
  const errorState = document.getElementById("result-error");

  const topName = document.getElementById("top-crop-name");
  const topFill = document.getElementById("top-confidence-fill");
  const topLabel = document.getElementById("top-confidence-label");
  const topSeason = document.getElementById("top-season");
  const topWater = document.getElementById("top-water");
  const topTip = document.getElementById("top-tip");
  const runner1 = document.getElementById("runner-1");
  const runner2 = document.getElementById("runner-2");

  let debounceTimer = null;

  // BUGFIX: fetch requests can resolve out of order (e.g. a debounced
  // request fired while dragging a slider can resolve *after* a later
  // manual "Analyze soil" click if the network happens to reorder them).
  // Without a guard, whichever response arrives last would overwrite the
  // screen even if it was answering an older, now-stale question -- this
  // is why the recommendation sometimes appeared "stuck" or reverted to
  // an old value after changing the sliders. `requestSeq` tags every
  // outgoing request with an incrementing id, and any response whose id
  // is not the most recent one is silently discarded.
  let requestSeq = 0;

  function clamp(key, val) {
    const min = parseFloat(sliders[key].min);
    const max = parseFloat(sliders[key].max);
    if (Number.isNaN(val)) return min;
    return Math.min(max, Math.max(min, val));
  }

  function formatChip(key, val) {
    const unit = CLIMATE_UNITS[key];
    let text;
    if (key === "ph") text = val.toFixed(1);
    else if (key === "temperature") text = val.toFixed(1) + "\u00b0";
    else text = Number.isInteger(val) ? String(val) : val.toFixed(1);
    return text + (unit ? " " + unit : "");
  }

  // Update the soil-core band heights + climate chip strip from current slider values.
  function updateVisuals() {
    ALL_KEYS.forEach((key) => {
      const val = parseFloat(sliders[key].value);

      if (NUTRIENT_KEYS.includes(key)) {
        const min = parseFloat(sliders[key].min);
        const max = parseFloat(sliders[key].max);
        const pct = Math.max(0, Math.min(1, (val - min) / (max - min)));
        const heightPct = 12 + pct * 76; // keep a thin core visible even near zero
        bands[key].style.height = heightPct + "%";
      }

      if (climateChips[key]) {
        climateChips[key].textContent = formatChip(key, val);
      }
    });
  }

  // Slider dragged -> reflect into its number box.
  function onSliderInput(key) {
    const val = parseFloat(sliders[key].value);
    numbers[key].value = val;
    updateVisuals();
    scheduleAnalyze();
  }

  // Number box edited -> clamp, reflect into its slider.
  function onNumberInput(key) {
    const raw = parseFloat(numbers[key].value);
    const clamped = clamp(key, raw);
    sliders[key].value = clamped;
    updateVisuals();
    scheduleAnalyze();
  }

  // Number box loses focus -> normalize display (e.g. snap back if left blank/invalid).
  function onNumberBlur(key) {
    numbers[key].value = sliders[key].value;
  }

  function currentValues() {
    const values = {};
    ALL_KEYS.forEach((key) => {
      values[key] = parseFloat(sliders[key].value);
    });
    return values;
  }

  async function analyze() {
    // Each call gets its own sequence id; only the response matching the
    // *latest* id is allowed to update the UI.
    const myRequestId = ++requestSeq;

    errorState.classList.add("hidden");

    let res;
    let data;
    try {
      res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(currentValues()),
      });
    } catch (networkErr) {
      // fetch() itself throws on network failure (server down, offline, etc).
      if (myRequestId !== requestSeq) return; // a newer request has since started
      showError("Could not reach the server. Check your connection and try again.");
      return;
    }

    if (myRequestId !== requestSeq) return; // stale response, a newer request is in flight

    try {
      data = await res.json();
    } catch (parseErr) {
      if (myRequestId !== requestSeq) return;
      showError("The server returned an unexpected response. Please try again.");
      return;
    }

    if (myRequestId !== requestSeq) return; // stale response, ignore

    if (!res.ok) {
      showError((data && data.error) || "Something went wrong.");
      return;
    }

    renderResults(data.predictions);
  }

  function showError(message) {
    emptyState.classList.add("hidden");
    resultContent.classList.add("hidden");
    errorState.classList.remove("hidden");
    errorState.textContent = message;
  }

  function renderResults(predictions) {
    if (!predictions || predictions.length === 0) return;

    emptyState.classList.add("hidden");
    errorState.classList.add("hidden");
    resultContent.classList.remove("hidden");

    const top = predictions[0];
    topName.textContent = top.crop.replace(/_/g, " ");
    topFill.style.width = top.confidence + "%";
    topLabel.textContent = top.confidence + "% confidence";
    topSeason.textContent = top.season;
    topWater.textContent = top.water;
    topTip.textContent = top.tip;

    const runners = [runner1, runner2];
    for (let i = 0; i < 2; i++) {
      const el = runners[i];
      const pred = predictions[i + 1];
      if (!pred) {
        el.style.display = "none";
        continue;
      }
      el.style.display = "flex";
      el.querySelector(".runner-name").textContent = pred.crop.replace(/_/g, " ");
      el.querySelector(".runner-conf").textContent = pred.confidence + "%";
    }
  }

  function scheduleAnalyze() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(analyze, 300);
  }

  ALL_KEYS.forEach((key) => {
    if (!sliders[key]) return;
    sliders[key].addEventListener("input", () => onSliderInput(key));
    numbers[key].addEventListener("input", () => onNumberInput(key));
    numbers[key].addEventListener("blur", () => onNumberBlur(key));
  });

  analyzeBtn.addEventListener("click", () => {
    // BUGFIX: previously a manual "Analyze soil" click did not cancel a
    // pending debounced auto-analyze from slider dragging. Both requests
    // would fire, and whichever happened to resolve last "won" -- which is
    // why clicking Analyze sometimes appeared to do nothing (an older,
    // slower request overwrote the button's own fresh result). Clearing
    // the timer here means a manual click always wins immediately.
    clearTimeout(debounceTimer);
    analyze();
  });

  // Initial paint
  updateVisuals();
  analyze();
})();

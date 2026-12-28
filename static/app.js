(() => {
  "use strict";

  const MAX_FILES = 20;

  const state = {
    queue: [],        // Array<{ id: string, file: File, previewUrl: string }>
    results: [],      // Array<ImageResultResponse>
    samples: [],      // Array<SampleMeta>
    mode: "stream",   // "stream" | "batch"
    isRunning: false,
  };

  const el = {
    statusDot: document.getElementById("statusDot"),
    modelMetaText: document.getElementById("modelMetaText"),
    ramValue: document.getElementById("ramValue"),

    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    queueSection: document.getElementById("queueSection"),
    queueCountLabel: document.getElementById("queueCountLabel"),
    queueList: document.getElementById("queueList"),
    clearQueueBtn: document.getElementById("clearQueueBtn"),

    modeButtons: document.querySelectorAll(".mode-btn"),
    modeHelpText: document.getElementById("modeHelpText"),
    scoreThresholdSlider: document.getElementById("scoreThresholdSlider"),
    scoreThresholdValue: document.getElementById("scoreThresholdValue"),
    minConfidenceSlider: document.getElementById("minConfidenceSlider"),
    minConfidenceValue: document.getElementById("minConfidenceValue"),

    analyzeBtn: document.getElementById("analyzeBtn"),
    analyzeBtnText: document.getElementById("analyzeBtnText"),
    progressWrap: document.getElementById("progressWrap"),
    progressLabel: document.getElementById("progressLabel"),
    progressPercent: document.getElementById("progressPercent"),
    progressFill: document.getElementById("progressFill"),
    errorBanner: document.getElementById("errorBanner"),

    samplesSection: document.getElementById("samplesSection"),
    samplesGrid: document.getElementById("samplesGrid"),
    runAllSamplesBtn: document.getElementById("runAllSamplesBtn"),

    kpiTotal: document.getElementById("kpiTotal"),
    kpiPhotos: document.getElementById("kpiPhotos"),
    kpiMale: document.getElementById("kpiMale"),
    kpiMalePct: document.getElementById("kpiMalePct"),
    kpiFemale: document.getElementById("kpiFemale"),
    kpiFemalePct: document.getElementById("kpiFemalePct"),
    kpiLatency: document.getElementById("kpiLatency"),
    kpiTotalTime: document.getElementById("kpiTotalTime"),

    barMalePct: document.getElementById("barMalePct"),
    barFemalePct: document.getElementById("barFemalePct"),
    ratioBarMale: document.getElementById("ratioBarMale"),
    ratioBarFemale: document.getElementById("ratioBarFemale"),

    exportCsvBtn: document.getElementById("exportCsvBtn"),
    exportJsonBtn: document.getElementById("exportJsonBtn"),
    resetResultsBtn: document.getElementById("resetResultsBtn"),

    emptyState: document.getElementById("emptyState"),
    resultsGrid: document.getElementById("resultsGrid"),

    lightboxModal: document.getElementById("lightboxModal"),
    modalTitle: document.getElementById("modalTitle"),
    modalMeta: document.getElementById("modalMeta"),
    modalImage: document.getElementById("modalImage"),
    modalDownloadBtn: document.getElementById("modalDownloadBtn"),
    modalCloseBtn: document.getElementById("modalCloseBtn"),
    modalFaceCount: document.getElementById("modalFaceCount"),
    modalFaceChips: document.getElementById("modalFaceChips"),
  };

  // ---------------------------------------------------------------------------
  // Utilities
  // ---------------------------------------------------------------------------

  const pad2 = (n) => String(n).padStart(2, "0");

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showError(msg) {
    if (!msg) {
      el.errorBanner.classList.add("hidden");
      el.errorBanner.textContent = "";
      return;
    }
    el.errorBanner.textContent = `ERR // ${msg}`;
    el.errorBanner.classList.remove("hidden");
  }

  function setRamDisplay(mb) {
    if (typeof mb === "number" && Number.isFinite(mb) && mb > 0) {
      el.ramValue.textContent = `${mb.toFixed(1)} MB`;
    }
  }

  function buildQueryString() {
    const scoreThreshold = Number(el.scoreThresholdSlider.value) || 0.65;
    const minConfidence = (Number(el.minConfidenceSlider.value) || 0) / 100.0;
    return new URLSearchParams({
      score_threshold: scoreThreshold.toFixed(2),
      min_confidence: minConfidence.toFixed(2),
    }).toString();
  }

  function setProgress(visible, label = "", percent = 0) {
    if (!visible) {
      el.progressWrap.classList.add("hidden");
      return;
    }
    el.progressWrap.classList.remove("hidden");
    el.progressLabel.textContent = label.toUpperCase();
    const clamped = Math.max(0, Math.min(100, Math.round(percent)));
    el.progressPercent.textContent = `${clamped}%`;
    el.progressFill.style.width = `${clamped}%`;
  }

  function setRunning(running) {
    state.isRunning = running;
    updateAnalyzeButton();
    el.runAllSamplesBtn.disabled = running || state.samples.length === 0;
    document.querySelectorAll(".sample-item").forEach((btn) => {
      btn.disabled = running;
    });
  }

  // ---------------------------------------------------------------------------
  // Health & Samples
  // ---------------------------------------------------------------------------

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      el.statusDot.className = "status-led ready";
      el.modelMetaText.textContent = `ONLINE · ${data.model.size_kb} KB`;
      setRamDisplay(data.telemetry.memory_rss_mb);
    } catch {
      el.statusDot.className = "status-led error";
      el.modelMetaText.textContent = "OFFLINE";
      showError("Cannot reach FastAPI backend.");
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      if (!res.ok) return;
      const data = await res.json();
      state.samples = data.samples || [];
      if (state.samples.length === 0) {
        el.samplesSection.classList.add("hidden");
        return;
      }
      renderSamples();
    } catch {
      el.samplesSection.classList.add("hidden");
    }
  }

  function renderSamples() {
    el.samplesGrid.innerHTML = "";
    state.samples.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-item";
      btn.title = sample.description;
      btn.innerHTML = `
        <img class="sample-thumb" src="${sample.thumb_url}" alt="${escapeHtml(sample.title)}" loading="lazy" />
        <span class="sample-caption">${escapeHtml(sample.title)}</span>
      `;
      btn.addEventListener("click", () => runSingleSample(sample));
      el.samplesGrid.appendChild(btn);
    });
  }

  // ---------------------------------------------------------------------------
  // Queue
  // ---------------------------------------------------------------------------

  function addFilesToQueue(fileList) {
    showError("");
    const incoming = Array.from(fileList).filter((f) => f.type.startsWith("image/"));
    if (incoming.length === 0) {
      showError("Select valid JPEG, PNG, or WebP images.");
      return;
    }

    const available = MAX_FILES - state.queue.length;
    if (available <= 0) {
      showError(`Queue limit reached (${MAX_FILES} max).`);
      return;
    }

    const toAdd = incoming.slice(0, available);
    if (incoming.length > available) {
      showError(`Added ${available} of ${incoming.length} files (${MAX_FILES} limit).`);
    }

    toAdd.forEach((file) => {
      state.queue.push({
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        file,
        previewUrl: URL.createObjectURL(file),
      });
    });

    renderQueue();
  }

  function removeFromQueue(id) {
    const idx = state.queue.findIndex((item) => item.id === id);
    if (idx === -1) return;
    URL.revokeObjectURL(state.queue[idx].previewUrl);
    state.queue.splice(idx, 1);
    renderQueue();
  }

  function clearQueue() {
    state.queue.forEach((item) => URL.revokeObjectURL(item.previewUrl));
    state.queue = [];
    el.fileInput.value = "";
    renderQueue();
  }

  function renderQueue() {
    const count = state.queue.length;
    el.queueSection.classList.toggle("hidden", count === 0);
    el.queueCountLabel.textContent = `${pad2(count)} QUEUED`;
    el.queueList.innerHTML = "";

    state.queue.forEach((item) => {
      const div = document.createElement("div");
      div.className = "queue-item";
      div.innerHTML = `
        <img src="${item.previewUrl}" alt="${escapeHtml(item.file.name)}" />
        <button type="button" class="queue-remove" aria-label="Remove">&times;</button>
      `;
      div.querySelector(".queue-remove").addEventListener("click", () => removeFromQueue(item.id));
      el.queueList.appendChild(div);
    });

    updateAnalyzeButton();
  }

  function updateAnalyzeButton() {
    const count = state.queue.length;
    el.analyzeBtn.disabled = state.isRunning || count === 0;
    if (state.isRunning) {
      el.analyzeBtnText.textContent = "RUNNING INFERENCE...";
    } else if (count === 0) {
      el.analyzeBtnText.textContent = "SELECT IMAGES";
    } else if (count === 1) {
      el.analyzeBtnText.textContent = "RUN 1 FRAME";
    } else {
      const suffix = state.mode === "stream" ? "STREAM" : "BATCH";
      el.analyzeBtnText.textContent = `RUN ${count} FRAMES [${suffix}]`;
    }
  }

  // ---------------------------------------------------------------------------
  // Inference Calls
  // ---------------------------------------------------------------------------

  async function runQueuedInference() {
    if (state.isRunning || state.queue.length === 0) return;
    showError("");
    setRunning(true);

    const files = state.queue.map((q) => q.file);
    const qs = buildQueryString();

    try {
      if (state.mode === "stream" || files.length === 1) {
        const failures = [];
        for (let i = 0; i < files.length; i++) {
          const file = files[i];
          setProgress(true, `Frame ${i + 1}/${files.length} · ${file.name}`, (i / files.length) * 100);
          const form = new FormData();
          form.append("file", file);

          try {
            const res = await fetch(`/api/predict?${qs}`, { method: "POST", body: form });
            if (!res.ok) {
              const errData = await res.json().catch(() => ({}));
              throw new Error(errData.detail || `HTTP ${res.status}`);
            }
            const item = await res.json();
            appendResult(item);
            setRamDisplay(item.memory_rss_mb);
          } catch (err) {
            failures.push(`${file.name}: ${err.message}`);
          }
        }
        setProgress(true, `Complete · ${files.length} frame(s)`, 100);
        if (failures.length > 0) showError(failures.join(" | "));
      } else {
        setProgress(true, `Sequential server batch · ${files.length} frames`, 35);
        const form = new FormData();
        files.forEach((f) => form.append("files", f));

        const res = await fetch(`/api/predict/batch?${qs}`, { method: "POST", body: form });
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || `HTTP ${res.status}`);
        }
        const batch = await res.json();
        (batch.results || []).forEach((item) => appendResult(item));
        setRamDisplay(batch.memory_rss_mb);
        setProgress(true, `Batch done · ${batch.summary.succeeded}/${batch.summary.total_images}`, 100);

        if (batch.errors && batch.errors.length > 0) {
          showError(batch.errors.map((e) => `${e.filename}: ${e.error}`).join(" | "));
        }
      }

      clearQueue();
    } catch (err) {
      showError(err.message || "Inference failed.");
    } finally {
      setRunning(false);
      setTimeout(() => setProgress(false), 1600);
    }
  }

  async function runSingleSample(sample) {
    if (state.isRunning) return;
    showError("");
    setRunning(true);
    setProgress(true, `Sample · ${sample.title}`, 40);

    try {
      const res = await fetch(`/api/samples/${encodeURIComponent(sample.id)}/predict?${buildQueryString()}`, {
        method: "POST",
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const item = await res.json();
      appendResult(item);
      setRamDisplay(item.memory_rss_mb);
      setProgress(true, `Done · ${item.processing_ms} ms`, 100);
    } catch (err) {
      showError(err.message);
    } finally {
      setRunning(false);
      setTimeout(() => setProgress(false), 1400);
    }
  }

  async function runAllSamples() {
    if (state.isRunning || state.samples.length === 0) return;
    showError("");
    setRunning(true);
    const qs = buildQueryString();

    try {
      for (let i = 0; i < state.samples.length; i++) {
        const s = state.samples[i];
        setProgress(true, `Sample ${i + 1}/${state.samples.length} · ${s.title}`, (i / state.samples.length) * 100);
        const res = await fetch(`/api/samples/${encodeURIComponent(s.id)}/predict?${qs}`, { method: "POST" });
        if (res.ok) {
          const item = await res.json();
          appendResult(item);
          setRamDisplay(item.memory_rss_mb);
        }
      }
      setProgress(true, `Completed ${state.samples.length} samples`, 100);
    } catch (err) {
      showError(err.message);
    } finally {
      setRunning(false);
      setTimeout(() => setProgress(false), 1500);
    }
  }

  // ---------------------------------------------------------------------------
  // Telemetry & Output Rendering
  // ---------------------------------------------------------------------------

  function appendResult(item) {
    state.results.unshift(item);
    renderTelemetry();
    renderFrames();
  }

  function resetResults() {
    state.results = [];
    renderTelemetry();
    renderFrames();
  }

  function renderTelemetry() {
    const totalFrames = state.results.length;
    const totalMale = state.results.reduce((acc, r) => acc + r.male, 0);
    const totalFemale = state.results.reduce((acc, r) => acc + r.female, 0);
    const totalFaces = totalMale + totalFemale;
    const totalMs = state.results.reduce((acc, r) => acc + r.processing_ms, 0);

    const malePct = totalFaces > 0 ? ((totalMale / totalFaces) * 100).toFixed(1) : "0.0";
    const femalePct = totalFaces > 0 ? ((totalFemale / totalFaces) * 100).toFixed(1) : "0.0";
    const avgMs = totalFrames > 0 ? Math.round(totalMs / totalFrames) : null;

    el.kpiTotal.textContent = pad2(totalFaces);
    el.kpiPhotos.textContent = `${totalFrames} FRAME${totalFrames === 1 ? "" : "S"}`;
    el.kpiMale.textContent = pad2(totalMale);
    el.kpiMalePct.textContent = `${malePct}%`;
    el.kpiFemale.textContent = pad2(totalFemale);
    el.kpiFemalePct.textContent = `${femalePct}%`;
    el.kpiLatency.textContent = avgMs !== null ? `${avgMs}ms` : "--";
    el.kpiTotalTime.textContent = totalFrames > 0 ? `TOTAL ${(totalMs / 1000).toFixed(2)}S` : "SEQUENTIAL CPU";

    el.barMalePct.textContent = `${malePct}%`;
    el.barFemalePct.textContent = `${femalePct}%`;
    el.ratioBarMale.style.width = `${totalFaces > 0 ? malePct : 0}%`;
    el.ratioBarFemale.style.width = `${totalFaces > 0 ? femalePct : 0}%`;

    const hasResults = totalFrames > 0;
    el.exportCsvBtn.disabled = !hasResults;
    el.exportJsonBtn.disabled = !hasResults;
    el.resetResultsBtn.disabled = !hasResults;
  }

  function renderFrames() {
    const hasResults = state.results.length > 0;
    el.emptyState.classList.toggle("hidden", hasResults);
    el.resultsGrid.classList.toggle("hidden", !hasResults);
    el.resultsGrid.innerHTML = "";

    state.results.forEach((item) => {
      const fig = document.createElement("figure");
      fig.className = "frame-item";
      fig.style.margin = "0";
      fig.innerHTML = `
        <button type="button" class="frame-trigger" title="Inspect full frame">
          <img src="${item.image}" alt="${escapeHtml(item.filename)}" loading="lazy" />
          <span class="frame-inspect">INSPECT ↗</span>
        </button>
        <figcaption class="frame-meta">
          <div class="frame-row">
            <span class="frame-name" title="${escapeHtml(item.filename)}">${escapeHtml(item.filename)}</span>
            <span class="frame-ms">${item.processing_ms} MS</span>
          </div>
          <div class="frame-counts">
            <span>M <strong>${pad2(item.male)}</strong></span>
            <span>F <strong>${pad2(item.female)}</strong></span>
            <span>Σ <strong>${pad2(item.total_faces)}</strong></span>
          </div>
        </figcaption>
      `;
      fig.querySelector(".frame-trigger").addEventListener("click", () => openLightbox(item));
      el.resultsGrid.appendChild(fig);
    });
  }

  function openLightbox(item) {
    el.modalTitle.textContent = item.filename;
    const procRes = item.processed_size ? `${item.processed_size[0]}×${item.processed_size[1]}` : "";
    el.modalMeta.textContent = `M ${pad2(item.male)} · F ${pad2(item.female)} · ${item.processing_ms} MS · ${procRes}`;
    el.modalImage.src = item.image;
    el.modalDownloadBtn.href = item.image;
    el.modalDownloadBtn.download = `annotated_${item.filename.replace(/\.[^.]+$/, "")}.jpg`;

    const faces = item.faces || [];
    el.modalFaceCount.textContent = String(faces.length);
    el.modalFaceChips.innerHTML = "";

    if (faces.length === 0) {
      el.modalFaceChips.innerHTML = `<span class="dim mono-xs">NO FACES DETECTED</span>`;
    } else {
      faces.forEach((f, idx) => {
        const span = document.createElement("span");
        span.className = `det-tag ${f.label === "male" ? "det-tag-male" : "det-tag-female"}`;
        const code = f.label === "male" ? "M" : "F";
        span.textContent = `#${pad2(idx + 1)} ${code} ${(f.confidence * 100).toFixed(0)}%`;
        el.modalFaceChips.appendChild(span);
      });
    }

    el.lightboxModal.classList.remove("hidden");
  }

  function closeLightbox() {
    el.lightboxModal.classList.add("hidden");
  }

  // ---------------------------------------------------------------------------
  // Exports
  // ---------------------------------------------------------------------------

  function triggerDownload(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function exportCsv() {
    const rows = [["filename", "male", "female", "total_faces", "processing_ms", "original_size", "processed_size"]];
    state.results.forEach((r) => {
      rows.push([
        `"${String(r.filename).replace(/"/g, '""')}"`,
        r.male,
        r.female,
        r.total_faces,
        r.processing_ms,
        r.original_size ? `${r.original_size[0]}x${r.original_size[1]}` : "",
        r.processed_size ? `${r.processed_size[0]}x${r.processed_size[1]}` : "",
      ]);
    });
    const m = state.results.reduce((a, r) => a + r.male, 0);
    const f = state.results.reduce((a, r) => a + r.female, 0);
    rows.push(["TOTAL", m, f, m + f, "", "", ""]);
    triggerDownload(rows.map((r) => r.join(",")).join("\n"), "facecount_report.csv", "text/csv;charset=utf-8");
  }

  function exportJson() {
    const m = state.results.reduce((a, r) => a + r.male, 0);
    const f = state.results.reduce((a, r) => a + r.female, 0);
    const payload = {
      generated_at: new Date().toISOString(),
      summary: { frames: state.results.length, male: m, female: f, total: m + f },
      frames: state.results.map(({ image, ...meta }) => meta),
    };
    triggerDownload(JSON.stringify(payload, null, 2), "facecount_report.json", "application/json");
  }

  // ---------------------------------------------------------------------------
  // Events
  // ---------------------------------------------------------------------------

  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });

  el.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      addFilesToQueue(e.target.files);
      el.fileInput.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      el.dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      el.dropzone.classList.remove("dragover");
    });
  });

  el.dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files.length > 0) {
      addFilesToQueue(e.dataTransfer.files);
    }
  });

  el.clearQueueBtn.addEventListener("click", clearQueue);
  el.analyzeBtn.addEventListener("click", runQueuedInference);
  el.runAllSamplesBtn.addEventListener("click", runAllSamples);

  el.modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      el.modeButtons.forEach((b) => b.classList.toggle("active", b === btn));
      el.modeHelpText.textContent =
        state.mode === "stream"
          ? "Sequential per-frame POST to /api/predict — minimal peak RAM."
          : "Single multipart POST to /api/predict/batch — processed sequentially on server.";
      updateAnalyzeButton();
    });
  });

  el.scoreThresholdSlider.addEventListener("input", () => {
    el.scoreThresholdValue.textContent = Number(el.scoreThresholdSlider.value).toFixed(2);
  });

  el.minConfidenceSlider.addEventListener("input", () => {
    el.minConfidenceValue.textContent = `${el.minConfidenceSlider.value}%`;
  });

  el.exportCsvBtn.addEventListener("click", exportCsv);
  el.exportJsonBtn.addEventListener("click", exportJson);
  el.resetResultsBtn.addEventListener("click", resetResults);

  el.modalCloseBtn.addEventListener("click", closeLightbox);
  el.lightboxModal.addEventListener("click", (e) => {
    if (e.target === el.lightboxModal) closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !el.lightboxModal.classList.contains("hidden")) {
      closeLightbox();
    }
  });

  loadHealth();
  loadSamples();
  renderTelemetry();
})();

(() => {
  const state = {
    activeGame: "mtg",
    activeSessionId: 1,
    activeBinderId: Number(localStorage.getItem("ventuno_active_binder_id") || "0") || null,
    binders: [],
    binderItemsRaw: [],
    binderMeta: null,
    binderSort: localStorage.getItem("ventuno_binder_sort") || "set_num",
    binderColors: new Set(),
    binderColorMode: "any",
    binderView: "grid",
    activeTab: "scan",
    lastScan: null,
    lastReview: null,
    stagedFrame: null,
    isBusy: false,
    reassignScan: null,
    reassignSelectedCard: null,
    activeBinderItem: null,
    lastDiagnostics: null,
    lastDiagKey: null,
    lastReviewCount: -1,
    lastCollectionCount: -1,
    selectedScanIds: new Set(),
    collectionItems: [],
    lastCheckedIdx: null,
    suppressCollectionReload: false,
    chimeEnabled: true,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.add("hidden"), 2800);
  }

  function playChime(ok = true) {
    if (!state.chimeEnabled || !window.AudioContext) return;
    try {
      const ctx = new AudioContext();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = ok ? 880 : 340;
      gain.gain.value = 0.08;
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + (ok ? 0.1 : 0.22));
    } catch (_) {}
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || res.statusText);
    }
    return res.json();
  }

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      state.activeTab = btn.dataset.tab;
      $("tab-" + btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "review") loadReview();
      if (btn.dataset.tab === "collection") loadCollection();
      if (btn.dataset.tab === "binders") loadBinders(true);
      if (btn.dataset.tab === "calibrate") loadCameraControls();
    });
  });

  function updateStepIndicator(step) {
    const s1 = $("step-1-chip");
    const s2 = $("step-2-chip");
    const s3 = $("step-3-chip");
    if (!s1 || !s2 || !s3) return;
    [s1, s2, s3].forEach((el) => { el.classList.remove("active", "done"); });
    if (step === 1) {
      s1.classList.add("active");
    } else if (step === 2) {
      s1.classList.add("done");
      s2.classList.add("active");
    } else if (step === 3) {
      s1.classList.add("done");
      s2.classList.add("done");
      s3.classList.add("active");
    }
  }

  function renderStagedFrame(staged) {
    state.stagedFrame = staged || null;
    const panel = $("staged-panel");
    if (!panel) return;
    if (!staged || !staged.stage_id) {
      panel.classList.add("hidden");
      updateStepIndicator(state.lastScan || state.lastReview ? 3 : 1);
      return;
    }
    panel.classList.remove("hidden");
    updateStepIndicator(2);
    const roiOn = $("staged-roi-toggle") && $("staged-roi-toggle").checked;
    const sep = staged.preview_url.includes("?") ? "&" : "?";
    $("staged-preview-img").src = `${staged.preview_url}${sep}roi=${roiOn ? "true" : "false"}`;

    const g = staged.geometry || {};
    $("staged-metrics").textContent = `Sharpness: ${g.sharpness ?? "—"} · Glare: ${g.glare_pct ?? 0}% · Burst: ${staged.burst_frames_used || 1} frame(s) · Rotation: ${staged.rotation_deg || 0}°`;

    const pill = $("staged-status-pill");
    const warnList = $("staged-warnings");
    warnList.innerHTML = "";
    if (staged.warnings && staged.warnings.length) {
      pill.textContent = "Check Framing";
      pill.className = "pill warn";
      staged.warnings.forEach((w) => {
        const li = document.createElement("li");
        li.textContent = w;
        warnList.appendChild(li);
      });
      warnList.classList.remove("hidden");
    } else {
      pill.textContent = "Framed & Ready";
      pill.className = "pill ok";
      warnList.classList.add("hidden");
    }
  }

  function renderDiagnostics(diag) {
    if (!diag) return;
    state.lastDiagnostics = diag;
    const ocr = diag.ocr || {};
    const geo = diag.geometry || {};
    const cands = (diag.candidates || [])
      .map((c, idx) => `  ${idx + 1}. ${c.name} (${(c.set_code || "").toUpperCase()} #${c.collector_number || "-"}) score=${Math.round((c.score || 0) * 100)}% [name=${Math.round((c.name_score || 0) * 100)}%, col=+${Math.round((c.collector_bonus || 0) * 100)}%${c.visual_score != null ? `, vis=${Math.round(c.visual_score * 100)}%` : ""}]`)
      .join("\n");
    const lines = [
      `Decision: ${diag.decision} (${diag.reason}) · Confidence: ${Math.round((diag.confidence || 0) * 100)}%`,
      `Geometry: sharp=${geo.sharpness ?? "-"} | glare=${geo.glare_pct ?? "-"}% | area=${geo.area_ratio ?? "-"} | aspect=${geo.aspect_ratio ?? "-"} | rot180=${geo.rotated_180 ? "yes" : "no"}`,
      `OCR Title: ${ocr.title_text || "(none)"} | Set: ${ocr.set_code || "-"} | Collector #: ${ocr.collector_number || "-"}`,
      `Raw OCR: ${(ocr.raw_lines || []).join(" | ") || "(empty)"}`,
      `Top Candidates:\n${cands || "  (none)"}`,
    ];
    $("diag-box").textContent = lines.join("\n");
  }

  function cardImageUrl(item, highRes = false) {
    if (!item) return "";
    if (highRes && item.online_image_large_url) return item.online_image_large_url;
    if (item.online_image_url) {
      return highRes ? item.online_image_url.replace("/small/", "/normal/") : item.online_image_url;
    }
    if (item.image_path) return `/api/scans/${encodeURIComponent(item.image_path)}`;
    return "";
  }

  function renderLastScan(scan) {
    state.lastScan = scan;
    state.lastReview = null;
    $("last-scan-empty").classList.add("hidden");
    $("last-review-body").classList.add("hidden");
    $("last-scan-body").classList.remove("hidden");
    $("last-scan-name").textContent = scan.name;
    $("last-scan-set").textContent = `${scan.game_id.toUpperCase()} · ${scan.set_name || scan.set_code.toUpperCase()} #${scan.collector_number || "—"}`;
    $("last-scan-price").textContent = scan.price_usd != null ? `$${Number(scan.price_usd).toFixed(2)} USD` : "Price N/A";
    $("last-confidence").textContent = `Accepted · ${Math.round((scan.confidence || 0) * 100)}%`;
    $("last-confidence").className = "pill ok";
    $("last-finish-select").value = scan.finish || "nonfoil";
    const imgUrl = cardImageUrl(scan, true);
    if (imgUrl) {
      $("last-scan-img").src = imgUrl;
    }
  }

  function renderLastReview(review) {
    state.lastReview = review;
    $("last-scan-empty").classList.add("hidden");
    $("last-scan-body").classList.add("hidden");
    $("last-review-body").classList.remove("hidden");
    $("last-confidence").textContent = `Needs Review · ${Math.round((review.confidence || 0) * 100)}%`;
    $("last-confidence").className = "pill warn";
    $("last-review-title").textContent = review.raw_ocr_text ? `OCR: ${review.raw_ocr_text.slice(0, 60)}` : "Needs Confirmation";
    $("last-review-meta").textContent = `${(review.game_id || "").toUpperCase()} · ${review.reason} · Pick the right card below to confirm & save training sample:`;
    if (review.image_path) {
      $("last-review-img").src = `/api/scans/${encodeURIComponent(review.image_path)}`;
    }
    const candsWrap = $("last-review-cands");
    candsWrap.innerHTML = "";
    if ($("last-review-search")) $("last-review-search").value = "";
    if ($("last-review-search-results")) $("last-review-search-results").innerHTML = "";
    (review.candidates || []).slice(0, 4).forEach((c) => {
      const b = document.createElement("button");
      b.className = "btn cand-btn";
      b.innerHTML = `<span>Confirm: ${escapeHtml(c.card.name)} (${escapeHtml((c.card.set_code || "").toUpperCase())} #${escapeHtml(c.card.collector_number)})</span><span>${Math.round((c.score || 0) * 100)}%</span>`;
      b.addEventListener("click", () => {
        const fin = $("last-review-finish").value || "nonfoil";
        const addToBinder = $("last-review-add-binder") && $("last-review-add-binder").checked;
        const bid = addToBinder ? state.activeBinderId : null;
        resolveReview(review.id, c.card.game_id, c.card.printing_id, fin, bid);
      });
      candsWrap.appendChild(b);
    });
  }

  function updateExportLinks() {
    const scope = $("col-session-filter") ? $("col-session-filter").value : "active";
    const qs = scope === "active" && state.activeSessionId ? `?session_id=${encodeURIComponent(state.activeSessionId)}` : "";
    if ($("exp-archidekt")) $("exp-archidekt").href = `/api/export/archidekt${qs}`;
    if ($("exp-csv")) $("exp-csv").href = `/api/export/csv${qs}`;
    if ($("exp-json")) $("exp-json").href = `/api/export/json${qs}`;
    if ($("exp-obsidian")) $("exp-obsidian").href = `/api/export/obsidian${qs}`;
  }

  function prependRecent(label, tag, ok = true) {
    const li = document.createElement("li");
    const ts = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    li.innerHTML = `<span>${escapeHtml(ts)} · ${escapeHtml(label)}</span><span class="pill ${ok ? "ok" : "warn"}">${escapeHtml(tag)}</span>`;
    const list = $("recent-feed");
    list.prepend(li);
    while (list.children.length > 30) list.removeChild(list.lastChild);
  }

  function renderRecentList(scans) {
    const list = $("recent-feed");
    list.innerHTML = "";
    if (!scans.length) {
      list.innerHTML = '<li class="subtle">No scans in this session yet.</li>';
      return;
    }
    scans.forEach((s) => {
      const li = document.createElement("li");
      const dt = s.created_at ? new Date(s.created_at) : null;
      const ts = dt && !isNaN(dt.getTime())
        ? dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
        : "";
      const finishTag = s.finish && s.finish !== "nonfoil" ? ` · ${s.finish}` : "";
      li.innerHTML = `<span>${escapeHtml(ts ? ts + " · " : "")}${escapeHtml(s.name)} (${escapeHtml((s.set_code || "").toUpperCase())} #${escapeHtml(s.collector_number || "—")}${escapeHtml(finishTag)})</span><span class="pill ok">${Math.round((s.confidence || 0) * 100)}%</span>`;
      list.appendChild(li);
    });
  }

  async function refreshStatus() {
    const data = await api("/api/status");
    state.activeGame = data.active_game;
    state.activeSessionId = data.active_session_id;
    $("game-select").value = data.active_game;
    $("auto-scan-toggle").checked = data.auto_scan;
    $("roi-toggle").checked = data.show_roi_overlay;

    const prevReview = state.lastReviewCount;
    const prevCol = state.lastCollectionCount;
    state.lastReviewCount = data.summary.pending_review;
    state.lastCollectionCount = data.summary.total_cards;

    $("review-badge").textContent = data.summary.pending_review;
    $("collection-badge").textContent = data.summary.total_cards;
    if ($("binders-badge") && data.total_binder_cards != null) {
      $("binders-badge").textContent = data.total_binder_cards;
    }
    $("session-value").textContent = `$${Number(data.summary.estimated_value_usd).toFixed(2)}`;

    // Keep Review / Collection tabs & Last Scanned Card live even if WebSocket reconnected
    if (prevReview !== -1 && data.summary.pending_review !== prevReview) {
      if (state.activeTab === "review") loadReview();
    }
    if (prevCol !== -1 && data.summary.total_cards !== prevCol) {
      if (state.activeTab === "collection" && !state.suppressCollectionReload) loadCollection();
      hydrateLatestScan();
    }

    // If the most recent scan is waiting in the Review Queue, show it inline right on the Scan tab
    if (
      data.latest_pending_review &&
      data.last_diagnostics &&
      data.last_diagnostics.decision === "needs_review" &&
      (!state.lastReview || state.lastReview.id !== data.latest_pending_review.id)
    ) {
      renderLastReview(data.latest_pending_review);
    }

    updateExportLinks();

    const m = data.metrics || {};
    if (data.staged_frame && (!state.stagedFrame || state.stagedFrame.stage_id !== data.staged_frame.stage_id)) {
      renderStagedFrame(data.staged_frame);
    } else if (!data.staged_frame && state.stagedFrame) {
      renderStagedFrame(null);
    }

    if (state.isBusy) {
      // Keep active scanning status visible until the request finishes
    } else if (m.trigger_state === "staged" || state.stagedFrame) {
      $("metric-card").textContent = "Framed — Ready to Process";
      $("metric-card").className = "pill ok";
    } else if (m.trigger_state === "locked") {
      $("metric-card").textContent = "Card Locked (Swap Next)";
      $("metric-card").className = "pill ok";
    } else if (m.has_card && m.trigger_state === "settling") {
      $("metric-card").textContent = "New Card — Settling...";
      $("metric-card").className = "pill warn";
    } else if (m.has_card && m.frame_ready) {
      $("metric-card").textContent = "Card Framed — Click Frame Card";
      $("metric-card").className = "pill ok";
    } else if (m.has_card) {
      $("metric-card").textContent = m.edge_warning ? "Near Edge — Slide Inward" : "Card Detected";
      $("metric-card").className = "pill warn";
    } else {
      $("metric-card").textContent = "Step 1: Place Card in Guide";
      $("metric-card").className = "pill";
    }
    $("metric-sharp").textContent = `Sharpness: ${m.sharpness ?? 0}`;
    $("metric-glare").textContent = `Glare: ${m.glare_pct ?? 0}%`;
    $("metric-glare").className = "pill " + ((m.glare_pct || 0) > 15 ? "warn" : "");

    const countsEl = $("catalog-counts");
    countsEl.innerHTML = "";
    const counts = data.catalog_counts || {};
    Object.entries(counts).forEach(([g, c]) => {
      const span = document.createElement("span");
      span.className = "pill";
      span.textContent = `${g.toUpperCase()}: ${c.toLocaleString()} cards`;
      countsEl.appendChild(span);
    });

    const calCountsEl = $("cal-counts");
    if (calCountsEl) {
      calCountsEl.innerHTML = "";
      const calCounts = data.calibration_counts || {};
      const entries = Object.entries(calCounts);
      if (!entries.length) {
        const span = document.createElement("span");
        span.className = "pill";
        span.textContent = "0 lossless training samples yet";
        calCountsEl.appendChild(span);
      } else {
        entries.forEach(([g, c]) => {
          const span = document.createElement("span");
          span.className = "pill ok";
          span.textContent = `${g.toUpperCase()}: ${c} lossless sample${c === 1 ? "" : "s"}`;
          calCountsEl.appendChild(span);
        });
      }
    }

    const activeCount = data.active_game === "auto"
      ? (counts.mtg || 0) + (counts.cyberpunk || 0)
      : (counts[data.active_game] || 0);
    const banner = $("empty-catalog-banner");
    if (activeCount === 0) {
      $("empty-catalog-text").textContent = `${data.active_game.toUpperCase()} catalog has 0 cards synced — sync before scanning!`;
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    const ts = data.tailscale || {};
    const tsBadge = $("ts-badge");
    const tsBox = $("ts-url-box");
    const tsCopy = $("ts-copy-btn");
    if (ts.connected && ts.https_url) {
      tsBadge.textContent = "Tailnet Connected";
      tsBadge.className = "pill ok";
      tsBox.textContent = `${ts.https_url} (${ts.tailscale_ip || "tailnet"})`;
      tsCopy.dataset.url = ts.https_url;
      tsCopy.classList.remove("hidden");
    } else {
      tsBadge.textContent = ts.installed ? "Not Connected" : "Not Installed";
      tsBadge.className = "pill";
      tsCopy.classList.add("hidden");
    }

    const stg = data.scans_storage;
    if (stg && $("storage-badge")) {
      $("storage-badge").textContent = `${stg.file_count} files · ${stg.total_mb} MB`;
      if ($("storage-info")) {
        $("storage-info").textContent = stg.prunable_count > 0
          ? `${stg.prunable_count} old local scan file(s) (${stg.prunable_mb} MB) can be safely pruned — accepted cards use online artwork instead.`
          : "Local scan cache is clean — accepted cards use online artwork (Scryfall/catalog) with zero extra disk usage.";
      }
      if ($("prune-scans-btn")) {
        $("prune-scans-btn").disabled = stg.prunable_count === 0;
      }
    }

    const leds = data.leds;
    if (leds && $("led-badge")) {
      if (leds.connected) {
        $("led-badge").textContent = `Connected (${leds.state})`;
        $("led-badge").className = "pill ok";
      } else if (leds.enabled) {
        $("led-badge").textContent = leds.last_error ? "Permission / Bridge Error" : `Standby (${leds.state})`;
        $("led-badge").className = leds.last_error ? "pill warn" : "pill";
      } else {
        $("led-badge").textContent = "Disabled";
        $("led-badge").className = "pill";
      }
      if ($("led-info") && leds.last_error) {
        $("led-info").textContent = leds.last_error;
      }
    }

    if (data.last_diagnostics) {
      const diagKey = `${data.last_diagnostics.crop_url || ""}|${data.last_diagnostics.decision}|${data.last_diagnostics.confidence}`;
      if (diagKey !== state.lastDiagKey) {
        state.lastDiagKey = diagKey;
        renderDiagnostics(data.last_diagnostics);
      }
    }
  }

  async function hydrateLatestScan() {
    try {
      const qs = state.activeSessionId ? `session_id=${encodeURIComponent(state.activeSessionId)}&limit=15` : "limit=15";
      const data = await api(`/api/collection?${qs}`);
      const items = data.items || [];
      renderRecentList(items);
      if (items.length) {
        if (!state.lastReview && (!state.lastScan || state.lastScan.id !== items[0].id)) {
          renderLastScan(items[0]);
        }
      } else if (!state.lastReview) {
        state.lastScan = null;
        $("last-scan-body").classList.add("hidden");
        $("last-review-body").classList.add("hidden");
        $("last-scan-empty").classList.remove("hidden");
        $("last-confidence").textContent = "—";
        $("last-confidence").className = "pill";
      }
    } catch (_) {}
  }

  async function loadSessions() {
    const data = await api("/api/sessions");
    const sel = $("session-select");
    sel.innerHTML = "";
    data.sessions.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.name;
      if (s.id === data.active_session_id) opt.selected = true;
      sel.appendChild(opt);
    });
  }

  async function loadReview() {
    const data = await api("/api/review");
    const wrap = $("review-list");
    wrap.innerHTML = "";
    if (!data.items.length) {
      wrap.innerHTML = '<div class="empty-state">No pending review items. Nice!</div>';
      return;
    }
    data.items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "review-card";
      const imgHtml = item.image_path
        ? `<img src="/api/scans/${encodeURIComponent(item.image_path)}" alt="Flagged crop" />`
        : "";
      card.innerHTML = `
        <div class="review-top">
          ${imgHtml}
          <div>
            <span class="pill warn">${escapeHtml(item.reason)}</span>
            <p class="subtle">Game: ${escapeHtml((item.game_id || "").toUpperCase())} · ${Math.round((item.confidence || 0) * 100)}%</p>
            <p class="subtle">OCR: ${escapeHtml(item.raw_ocr_text || "(empty)")}</p>
            <select class="rev-finish" style="margin-top:6px;">
              <option value="nonfoil">Non-Foil</option>
              <option value="foil">Foil</option>
              <option value="etched">Etched</option>
              <option value="promo">Promo</option>
            </select>
          </div>
        </div>
        <div class="cand-list"></div>
        <div class="inline-controls">
          <input type="search" class="rev-search" placeholder="Manual search in ${escapeHtml(item.game_id)}..." />
          <button class="btn btn-danger btn-sm rev-discard">Discard</button>
        </div>
        <div class="rev-search-results"></div>
      `;
      const finishSel = card.querySelector(".rev-finish");
      const candList = card.querySelector(".cand-list");
      (item.candidates || []).forEach((c) => {
        const b = document.createElement("button");
        b.className = "btn cand-btn";
        b.innerHTML = `<span>${escapeHtml(c.card.name)} (${escapeHtml((c.card.set_code || "").toUpperCase())} #${escapeHtml(c.card.collector_number)})</span><span>${Math.round((c.score || 0) * 100)}%</span>`;
        b.addEventListener("click", () => resolveReview(item.id, c.card.game_id, c.card.printing_id, finishSel.value));
        candList.appendChild(b);
      });

      const searchInput = card.querySelector(".rev-search");
      const resultsBox = card.querySelector(".rev-search-results");
      searchInput.addEventListener("input", async () => {
        const q = searchInput.value.trim();
        if (q.length < 2) { resultsBox.innerHTML = ""; return; }
        const res = await api(`/api/catalog/search?game_id=${encodeURIComponent(item.game_id)}&q=${encodeURIComponent(q)}&limit=5`);
        resultsBox.innerHTML = "";
        res.items.forEach((c) => {
          const b = document.createElement("button");
          b.className = "btn cand-btn";
          b.textContent = `${c.name} (${c.set_code.toUpperCase()} #${c.collector_number})`;
          b.addEventListener("click", () => resolveReview(item.id, c.game_id, c.printing_id, finishSel.value));
          resultsBox.appendChild(b);
        });
      });

      card.querySelector(".rev-discard").addEventListener("click", async () => {
        await api(`/api/review/${item.id}/discard`, { method: "POST" });
        showToast("Review item discarded");
        loadReview();
        refreshStatus();
      });
      wrap.appendChild(card);
    });
  }

  async function resolveReview(reviewId, gameId, printingId, finish = "nonfoil", binderId = null) {
    const payload = { game_id: gameId, printing_id: printingId, finish };
    if (binderId) payload.binder_id = Number(binderId);
    const res = await api(`/api/review/${reviewId}/resolve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderLastScan(res);
    const addedNote = res.binder_item ? " + added to binder!" : "";
    showToast(
      res.training_sample_saved
        ? `Card confirmed & training sample saved${addedNote}`
        : `Card confirmed${addedNote}`
    );
    loadReview();
    hydrateLatestScan();
    if (res.binder_item) loadBinders(state.activeTab === "binders");
    refreshStatus();
  }

  async function loadBinders(loadItems = false) {
    const data = await api("/api/binders");
    state.binders = data.binders || [];
    if ($("binders-badge")) $("binders-badge").textContent = data.total_binder_cards ?? 0;

    if (!state.binders.some((b) => b.id === state.activeBinderId)) {
      state.activeBinderId = state.binders.length ? state.binders[0].id : null;
    }
    if (state.activeBinderId) {
      localStorage.setItem("ventuno_active_binder_id", String(state.activeBinderId));
    }

    ["last-binder-select", "last-review-binder-select", "col-binder-select", "binder-select"].forEach((selId) => {
      const sel = $(selId);
      if (!sel) return;
      sel.innerHTML = "";
      state.binders.forEach((b) => {
        const opt = document.createElement("option");
        opt.value = b.id;
        opt.textContent = `${b.name} (${b.total_cards})`;
        if (b.id === state.activeBinderId) opt.selected = true;
        sel.appendChild(opt);
      });
    });

    updateBinderExportLinks();
    if (loadItems && state.activeBinderId) {
      await loadBinderItems();
    }
  }

  function updateBinderExportLinks() {
    if (!state.activeBinderId) return;
    const base = `/api/binders/${encodeURIComponent(state.activeBinderId)}/export`;
    if ($("binder-exp-archidekt")) $("binder-exp-archidekt").href = `${base}/archidekt`;
    if ($("binder-exp-csv")) $("binder-exp-csv").href = `${base}/csv`;
    if ($("binder-exp-json")) $("binder-exp-json").href = `${base}/json`;
    if ($("binder-exp-obsidian")) $("binder-exp-obsidian").href = `${base}/obsidian`;
  }

  async function promptCreateBinder() {
    const name = prompt("New binder or collection name:", "Trade Binder");
    if (!name || !name.trim()) return null;
    const kindInput = (prompt("Type (binder, collection, trade, or deck):", "binder") || "binder").trim().toLowerCase();
    const kind = ["binder", "collection", "trade", "deck"].includes(kindInput) ? kindInput : "binder";
    const created = await api("/api/binders", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name.trim(), kind, game_id: "all" }),
    });
    state.activeBinderId = created.id;
    localStorage.setItem("ventuno_active_binder_id", String(created.id));
    await loadBinders(state.activeTab === "binders");
    showToast(`Created ${kind} "${created.name}"`);
    return created;
  }

  async function addScanIdToActiveBinder(scanId, finish = null) {
    if (!state.activeBinderId) {
      await loadBinders(false);
    }
    if (!state.activeBinderId) return;
    const body = { scan_id: Number(scanId), quantity: 1 };
    if (finish) body.finish = finish;
    const res = await api(`/api/binders/${state.activeBinderId}/items/from-scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const bName = res.binder ? res.binder.name : "Binder";
    showToast(`Added ${res.item.name} to "${bName}" (×${res.item.quantity})`);
    await loadBinders(state.activeTab === "binders");
    refreshStatus();
  }

  const WUBRG_ORDER = ["W", "U", "B", "R", "G"];
  const CPK_COLOR_ORDER = ["R", "Y", "G", "B"];
  const CPK_COLOR_META = {
    R: { label: "R", name: "Red", cls: "mana-R" },
    Y: { label: "Y", name: "Yellow", cls: "mana-Y" },
    G: { label: "G", name: "Green", cls: "mana-G" },
    B: { label: "B", name: "Blue", cls: "mana-U" },
  };

  function parseCollectorNumber(val) {
    const s = String(val || "").trim().toLowerCase();
    if (!s) return { num: 999999, suffix: "" };
    const m = s.match(/^([a-z]*)(\d+)(.*)$/);
    if (m) {
      return { prefix: m[1] || "", num: parseInt(m[2], 10), suffix: m[3] || "" };
    }
    return { prefix: s, num: 999999, suffix: "" };
  }

  function compareSetAndNumber(a, b) {
    const sa = String(a.set_code || "").toLowerCase();
    const sb = String(b.set_code || "").toLowerCase();
    if (sa !== sb) return sa.localeCompare(sb);
    const ca = parseCollectorNumber(a.collector_number);
    const cb = parseCollectorNumber(b.collector_number);
    if (ca.prefix !== cb.prefix) return ca.prefix.localeCompare(cb.prefix);
    if (ca.num !== cb.num) return ca.num - cb.num;
    if (ca.suffix !== cb.suffix) return ca.suffix.localeCompare(cb.suffix);
    return String(a.name || "").localeCompare(String(b.name || ""));
  }

  function manaColorSortKey(item) {
    const gid = String(item.game_id || "").toLowerCase();
    if (gid === "cyberpunk") {
      const cols = Array.isArray(item.colors) ? item.colors.filter((c) => CPK_COLOR_ORDER.includes(c)) : [];
      if (cols.length >= 1) {
        return [10 + CPK_COLOR_ORDER.indexOf(cols[0]), cols.length, cols.join("")];
      }
      return [15, 0, ""];
    }
    const cols = Array.isArray(item.colors) ? item.colors.filter((c) => WUBRG_ORDER.includes(c)) : [];
    const ordered = WUBRG_ORDER.filter((c) => cols.includes(c));
    const isLand = String(item.card_type || "").toLowerCase().includes("land");
    if (ordered.length === 1) {
      return [WUBRG_ORDER.indexOf(ordered[0]), 1, ordered[0]];
    }
    if (ordered.length >= 2) {
      const sig = ordered.map((c) => WUBRG_ORDER.indexOf(c)).join("");
      return [5, ordered.length, sig];
    }
    return [isLand ? 7 : 6, 0, ""];
  }

  function matchesManaColorFilter(item, selected, mode) {
    if (!selected || selected.size === 0) return true;
    const gid = String(item.game_id || "").toLowerCase();
    const cpkSel = [...selected].filter((c) => c.startsWith("CPK:")).map((c) => c.slice(4));
    const mtgSel = [...selected].filter((c) => !c.startsWith("CPK:"));

    if (gid === "cyberpunk") {
      if (cpkSel.length === 0) return false;
      const cols = Array.isArray(item.colors) ? item.colors : [];
      return cpkSel.some((c) => cols.includes(c));
    }

    if (gid === "mtg") {
      if (mtgSel.length === 0) return false;
      const mtgSet = new Set(mtgSel);
      const cols = Array.isArray(item.colors) ? item.colors.filter((c) => WUBRG_ORDER.includes(c)) : [];
      const hasC = mtgSet.has("C");
      const hasM = mtgSet.has("M");
      const wubrgSel = mtgSel.filter((c) => WUBRG_ORDER.includes(c));

      if (mode === "all") {
        if (hasC && cols.length !== 0) return false;
        if (hasM && cols.length < 2) return false;
        for (const c of wubrgSel) {
          if (!cols.includes(c)) return false;
        }
        return true;
      }

      if (mode === "only") {
        if (cols.length === 0) {
          return hasC && !hasM;
        }
        if (hasM && cols.length < 2) return false;
        if (wubrgSel.length === 0) {
          return hasM ? cols.length >= 2 : false;
        }
        return cols.every((c) => wubrgSel.includes(c));
      }

      // Default: "any" — matches if card fits any selected color/bucket
      if (hasC && cols.length === 0) return true;
      if (hasM && cols.length >= 2) return true;
      return wubrgSel.some((c) => cols.includes(c));
    }

    return false;
  }

  function renderManaPipsHtml(item) {
    const gid = String(item.game_id || "").toLowerCase();
    if (gid === "cyberpunk") {
      const cols = Array.isArray(item.colors) ? CPK_COLOR_ORDER.filter((c) => item.colors.includes(c)) : [];
      if (!cols.length) return "";
      const names = cols.map((c) => (CPK_COLOR_META[c] ? CPK_COLOR_META[c].name : c)).join(" / ");
      return `<span class="mana-pips" title="Cyberpunk: ${escapeHtml(names)}">${cols.map((c) => {
        const meta = CPK_COLOR_META[c];
        return `<span class="mana-pip ${meta ? meta.cls : "mana-C"}">${meta ? meta.label : escapeHtml(c)}</span>`;
      }).join("")}</span>`;
    }
    if (gid !== "mtg") return "";
    const cols = Array.isArray(item.colors) ? WUBRG_ORDER.filter((c) => item.colors.includes(c)) : [];
    if (!cols.length) {
      const isLand = String(item.card_type || "").toLowerCase().includes("land");
      const label = isLand ? "L" : "C";
      const title = isLand ? "Land" : "Colorless";
      return `<span class="mana-pips" title="${title}"><span class="mana-pip mana-C">${label}</span></span>`;
    }
    return `<span class="mana-pips" title="${escapeHtml(cols.join(""))}">${cols.map((c) => `<span class="mana-pip mana-${c}">${c}</span>`).join("")}</span>`;
  }

  function updateColorFilterVisibility() {
    const mtgGroup = $("mtg-color-group");
    const cpkGroup = $("cpk-color-group");
    const modeSel = $("binder-color-mode");
    const bar = $("binder-color-bar");
    if (!bar || !mtgGroup || !cpkGroup) return;

    const gameFilter = $("binder-game-filter") ? $("binder-game-filter").value : "";
    const binderGame = state.binderMeta ? String(state.binderMeta.game_id || "all").toLowerCase() : "all";
    const presentGames = new Set((state.binderItemsRaw || []).map((it) => String(it.game_id || "").toLowerCase()));

    let showMtg = false;
    let showCpk = false;
    if (gameFilter === "mtg") {
      showMtg = true;
    } else if (gameFilter === "cyberpunk") {
      showCpk = true;
    } else if (gameFilter === "sorcery") {
      showMtg = false;
      showCpk = false;
    } else {
      // "All Games": auto-adapt to binder focus and actual cards inside this binder
      if (presentGames.size > 0) {
        showMtg = presentGames.has("mtg");
        showCpk = presentGames.has("cyberpunk");
      } else if (binderGame === "cyberpunk") {
        showCpk = true;
      } else if (binderGame === "mtg") {
        showMtg = true;
      } else {
        showMtg = true;
        showCpk = true;
      }
    }

    bar.classList.toggle("hidden", !showMtg && !showCpk);
    mtgGroup.classList.toggle("hidden", !showMtg);
    cpkGroup.classList.toggle("hidden", !showCpk);
    cpkGroup.classList.toggle("with-divider", showMtg && showCpk);
    if (modeSel) modeSel.classList.toggle("hidden", !showMtg);

    // Drop hidden-game selections so switching game filter never leaves invisible filters stuck on
    for (const tok of [...state.binderColors]) {
      if (tok.startsWith("CPK:") && !showCpk) state.binderColors.delete(tok);
      if (!tok.startsWith("CPK:") && !showMtg) state.binderColors.delete(tok);
    }
  }

  function updateManaColorButtonsUI() {
    updateColorFilterVisibility();
    const bar = $("binder-color-bar");
    if (!bar) return;
    bar.querySelectorAll(".mana-btn").forEach((btn) => {
      const c = btn.dataset.color;
      if (c === "ALL") {
        btn.classList.toggle("active", state.binderColors.size === 0);
      } else {
        btn.classList.toggle("active", state.binderColors.has(c));
      }
    });
  }

  function renderBinderItemsView() {
    const b = state.binderMeta;
    const rawItems = state.binderItemsRaw || [];
    if (!b) return;

    const filtered = rawItems.filter((it) =>
      matchesManaColorFilter(it, state.binderColors, state.binderColorMode)
    );
    const sortBy = state.binderSort || "set_num";
    const items = [...filtered].sort((a, c) => {
      if (sortBy === "name_asc") {
        const cmp = String(a.name || "").localeCompare(String(c.name || ""));
        return cmp !== 0 ? cmp : compareSetAndNumber(a, c);
      }
      if (sortBy === "name_desc") {
        const cmp = String(c.name || "").localeCompare(String(a.name || ""));
        return cmp !== 0 ? cmp : compareSetAndNumber(a, c);
      }
      if (sortBy === "color") {
        const ka = manaColorSortKey(a);
        const kc = manaColorSortKey(c);
        if (ka[0] !== kc[0]) return ka[0] - kc[0];
        if (ka[1] !== kc[1]) return ka[1] - kc[1];
        if (ka[2] !== kc[2]) return String(ka[2]).localeCompare(String(kc[2]));
        return compareSetAndNumber(a, c);
      }
      if (sortBy === "price_desc") {
        const pa = a.price_usd != null ? Number(a.price_usd) : -1;
        const pc = c.price_usd != null ? Number(c.price_usd) : -1;
        if (pc !== pa) return pc - pa;
        return compareSetAndNumber(a, c);
      }
      if (sortBy === "newest") {
        return (c.id || 0) - (a.id || 0);
      }
      // Default: "set_num"
      return compareSetAndNumber(a, c);
    });

    const filteredTag = state.binderColors.size > 0
      ? ` · showing ${items.length} of ${rawItems.length} matching color filter`
      : "";
    $("binder-stats").textContent = `${b.name} (${b.kind}) · ${b.total_cards} cards · ${b.unique_cards} unique · $${Number(b.estimated_value_usd).toFixed(2)} est.${filteredTag}`;
    if ($("binder-desc")) {
      if (b.description) {
        $("binder-desc").textContent = b.description;
        $("binder-desc").classList.remove("hidden");
      } else {
        $("binder-desc").textContent = "";
        $("binder-desc").classList.add("hidden");
      }
    }

    const grid = $("binder-grid");
    const tbody = $("binder-tbody");
    grid.innerHTML = "";
    tbody.innerHTML = "";

    if (!items.length) {
      const msg = rawItems.length
        ? 'No cards match your current Mana Color / search filter. Click <strong>All</strong> to reset.'
        : 'This binder is empty. Scan a card and click <strong>+ Add This Card to Binder</strong> under Last Scanned Card!';
      grid.innerHTML = `<div class="empty-state">${msg}</div>`;
      tbody.innerHTML = `<tr><td colspan="8" class="subtle">${rawItems.length ? "No cards match current filter." : "No cards in this binder yet."}</td></tr>`;
      return;
    }

    items.forEach((it) => {
      // Visual Binder Slot
      const slot = document.createElement("div");
      slot.className = "binder-slot";
      const slotImgUrl = cardImageUrl(it, true);
      const imgHtml = slotImgUrl
        ? `<img src="${escapeHtml(slotImgUrl)}" alt="${escapeHtml(it.name)}" loading="lazy" />`
        : `<div class="empty-state" style="padding:20px;text-align:center;">No card image</div>`;
      const finishBadge = it.finish && it.finish !== "nonfoil"
        ? `<span class="binder-finish-badge">${escapeHtml(it.finish)}</span>`
        : "";
      const noteHtml = it.notes ? `<p class="binder-note-line" title="${escapeHtml(it.notes)}">${escapeHtml(it.notes)}</p>` : "";
      const pipsHtml = renderManaPipsHtml(it);
      slot.innerHTML = `
        <div class="binder-slot-img-wrap" title="Click to view &amp; edit card">
          ${imgHtml}
          ${finishBadge}
          <span class="binder-qty-badge">×${escapeHtml(it.quantity)}</span>
        </div>
        <div class="binder-slot-meta">
          <h4 title="Click to view &amp; edit">${escapeHtml(it.name)}</h4>
          <p class="subtle">${escapeHtml((it.set_code || "").toUpperCase())} #${escapeHtml(it.collector_number || "—")} · ${it.price_usd != null ? "$" + Number(it.price_usd).toFixed(2) : "—"}${pipsHtml}</p>
          ${noteHtml}
          <div class="binder-slot-actions">
            <div>
              <button class="btn btn-sm b-dec" title="Decrease quantity">−</button>
              <button class="btn btn-sm b-inc" title="Increase quantity">+</button>
            </div>
            <div style="display:flex;gap:4px;">
              <button class="btn btn-sm b-edit" title="View &amp; edit card details">Edit</button>
              <button class="btn btn-danger btn-sm b-del" title="Remove from binder">×</button>
            </div>
          </div>
        </div>
      `;
      slot.querySelector(".binder-slot-img-wrap").addEventListener("click", () => openBinderItemModal(it));
      slot.querySelector("h4").addEventListener("click", () => openBinderItemModal(it));
      slot.querySelector(".b-edit").addEventListener("click", () => openBinderItemModal(it));
      slot.querySelector(".b-dec").addEventListener("click", async () => {
        if (it.quantity <= 1) {
          await api(`/api/binders/items/${it.id}`, { method: "DELETE" });
        } else {
          await api(`/api/binders/items/${it.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ quantity: it.quantity - 1 }),
          });
        }
        await loadBinders(true);
      });
      slot.querySelector(".b-inc").addEventListener("click", async () => {
        await api(`/api/binders/items/${it.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ quantity: it.quantity + 1 }),
        });
        await loadBinders(true);
      });
      slot.querySelector(".b-del").addEventListener("click", async () => {
        await api(`/api/binders/items/${it.id}`, { method: "DELETE" });
        await loadBinders(true);
      });
      grid.appendChild(slot);

      // Table Row
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${escapeHtml(it.quantity)}</td>
        <td><span class="pill">${escapeHtml(it.game_id)}</span></td>
        <td>${escapeHtml(it.name)}${pipsHtml}</td>
        <td>${escapeHtml((it.set_code || "").toUpperCase())} #${escapeHtml(it.collector_number || "—")}</td>
        <td>${escapeHtml(it.finish)}</td>
        <td class="subtle">${escapeHtml(it.notes || "—")}</td>
        <td>${it.price_usd != null ? "$" + Number(it.price_usd).toFixed(2) : "—"}</td>
        <td style="white-space:nowrap;">
          <button class="btn btn-sm bt-edit">View / Edit</button>
          <button class="btn btn-danger btn-sm bt-del">×</button>
        </td>
      `;
      tr.querySelector(".bt-edit").addEventListener("click", () => openBinderItemModal(it));
      tr.querySelector(".bt-del").addEventListener("click", async () => {
        await api(`/api/binders/items/${it.id}`, { method: "DELETE" });
        await loadBinders(true);
      });
      tbody.appendChild(tr);
    });
  }

  async function loadBinderItems() {
    if (!state.activeBinderId) return;
    const q = $("binder-search") ? $("binder-search").value.trim() : "";
    const g = $("binder-game-filter") ? $("binder-game-filter").value : "";
    const params = new URLSearchParams();
    if (q) params.set("search", q);
    if (g) params.set("game_id", g);
    updateBinderExportLinks();

    const data = await api(`/api/binders/${state.activeBinderId}/items?${params.toString()}`);
    state.binderMeta = data.binder;
    state.binderItemsRaw = data.items || [];
    if ($("binder-sort")) $("binder-sort").value = state.binderSort;
    updateManaColorButtonsUI();
    renderBinderItemsView();
  }

  function openEditBinderModal() {
    const cur = state.binders.find((b) => b.id === state.activeBinderId);
    if (!cur) return;
    $("edit-binder-name").value = cur.name || "";
    $("edit-binder-kind").value = cur.kind || "binder";
    $("edit-binder-game").value = cur.game_id || "all";
    $("edit-binder-desc").value = cur.description || "";
    $("edit-binder-modal").classList.remove("hidden");
    $("edit-binder-name").focus();
  }

  function closeEditBinderModal() {
    $("edit-binder-modal").classList.add("hidden");
  }

  function openBinderItemModal(item) {
    state.activeBinderItem = item;
    $("bitem-name").textContent = item.name;
    $("bitem-meta").textContent = `${(item.game_id || "").toUpperCase()} · ${item.set_name || (item.set_code || "").toUpperCase()} #${item.collector_number || "—"}`;
    const unit = item.price_usd != null ? `$${Number(item.price_usd).toFixed(2)} ea` : "Price N/A";
    const total = item.price_usd != null ? ` · $${(Number(item.price_usd) * item.quantity).toFixed(2)} total` : "";
    $("bitem-price").textContent = `${unit}${total}`;
    $("bitem-qty").value = item.quantity;
    $("bitem-finish").value = item.finish || "nonfoil";
    $("bitem-notes").value = item.notes || "";

    const itemImgUrl = cardImageUrl(item, true);
    if (itemImgUrl) {
      $("bitem-img").src = itemImgUrl;
      $("bitem-img-link").href = itemImgUrl;
      $("bitem-img-link").classList.remove("hidden");
      $("bitem-no-img").classList.add("hidden");
    } else {
      $("bitem-img-link").classList.add("hidden");
      $("bitem-no-img").classList.remove("hidden");
    }

    const moveSel = $("bitem-move-binder");
    moveSel.innerHTML = "";
    state.binders.forEach((b) => {
      const opt = document.createElement("option");
      opt.value = b.id;
      opt.textContent = b.name;
      if (b.id === item.binder_id) opt.selected = true;
      moveSel.appendChild(opt);
    });
    $("binder-item-modal").classList.remove("hidden");
  }

  function closeBinderItemModal() {
    state.activeBinderItem = null;
    $("binder-item-modal").classList.add("hidden");
  }

  function switchToTab(tabName) {
    const btn = document.querySelector(`.tab[data-tab="${tabName}"]`);
    if (btn) btn.click();
  }

  function updateCollectionBulkBar() {
    const count = state.selectedScanIds.size;
    if ($("col-selected-pill")) {
      $("col-selected-pill").textContent = `${count} selected`;
      $("col-selected-pill").className = "pill " + (count > 0 ? "ok" : "");
    }
    if ($("col-bulk-del-btn")) {
      $("col-bulk-del-btn").disabled = count === 0;
      $("col-bulk-del-btn").textContent = count > 0 ? `Delete Selected (${count})` : "Delete Selected";
    }
    if ($("col-bulk-binder-btn")) {
      $("col-bulk-binder-btn").disabled = count === 0;
    }
    if ($("col-select-all")) {
      const visibleCount = state.collectionItems.length;
      $("col-select-all").checked = visibleCount > 0 && count === visibleCount;
      $("col-select-all").indeterminate = count > 0 && count < visibleCount;
    }
  }

  function formatScanDate(iso) {
    if (!iso) return "—";
    const dt = new Date(iso);
    if (isNaN(dt.getTime())) return iso;
    return dt.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  }

  async function loadCollection() {
    const q = $("col-search").value.trim();
    const g = $("col-game-filter").value;
    const scope = $("col-session-filter") ? $("col-session-filter").value : "active";
    const sortBy = $("col-sort") ? $("col-sort").value : "newest";
    const params = new URLSearchParams();
    if (scope === "active" && state.activeSessionId) params.set("session_id", String(state.activeSessionId));
    if (q) params.set("search", q);
    if (g) params.set("game_id", g);
    updateExportLinks();
    const data = await api(`/api/collection?${params.toString()}`);
    const items = [...(data.items || [])];
    if (sortBy === "oldest") {
      items.sort((a, b) => (a.id || 0) - (b.id || 0));
    } else if (sortBy === "name") {
      items.sort((a, b) => String(a.name || "").localeCompare(String(b.name || "")));
    } else if (sortBy === "price") {
      items.sort((a, b) => (Number(b.price_usd || -1) - Number(a.price_usd || -1)));
    } else {
      items.sort((a, b) => (b.id || 0) - (a.id || 0));
    }

    state.collectionItems = items;
    state.lastCheckedIdx = null;
    const validIds = new Set(items.map((s) => s.id));
    state.selectedScanIds = new Set([...state.selectedScanIds].filter((id) => validIds.has(id)));
    $("collection-stats").textContent = `${data.summary.total_cards} cards · $${Number(data.summary.estimated_value_usd).toFixed(2)} est. (showing ${items.length})`;
    const tbody = $("collection-tbody");
    tbody.innerHTML = "";

    if (!items.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="subtle">No scanned cards in this view.</td></tr>';
      updateCollectionBulkBar();
      return;
    }

    items.forEach((s, idx) => {
      const tr = document.createElement("tr");
      const thumbUrl = cardImageUrl(s, false);
      const fullUrl = cardImageUrl(s, true);
      const thumbHtml = thumbUrl
        ? `<a href="${escapeHtml(fullUrl)}" target="_blank" rel="noopener"><img class="col-thumb" src="${escapeHtml(thumbUrl)}" alt="${escapeHtml(s.name)}" loading="lazy" /></a>`
        : "";
      const qtyTag = s.quantity > 1 ? ` <span class="pill">×${escapeHtml(s.quantity)}</span>` : "";
      tr.innerHTML = `
        <td><input type="checkbox" class="col-row-cb" ${state.selectedScanIds.has(s.id) ? "checked" : ""} aria-label="Select ${escapeHtml(s.name)}" /></td>
        <td>
          <div class="col-card-cell">
            ${thumbHtml}
            <div>
              <strong>${escapeHtml(s.name)}</strong>${qtyTag}
              <div class="subtle">${escapeHtml((s.game_id || "").toUpperCase())}</div>
            </div>
          </div>
        </td>
        <td>${escapeHtml((s.set_code || "").toUpperCase())} #${escapeHtml(s.collector_number || "—")}</td>
        <td>${escapeHtml(s.finish)}</td>
        <td class="subtle" style="white-space:nowrap;">${escapeHtml(formatScanDate(s.created_at))}</td>
        <td>${s.price_usd != null ? "$" + Number(s.price_usd).toFixed(2) : "—"}</td>
        <td style="white-space:nowrap;">
          <button class="btn btn-sm col-fix" title="Fix / reassign this scan to another card">Fix</button>
          <button class="btn btn-sm col-add-binder" title="Add to active binder">+ Binder</button>
          <button class="btn btn-danger btn-sm col-del" title="Delete scan">Delete</button>
        </td>
      `;
      const cb = tr.querySelector(".col-row-cb");
      cb.addEventListener("click", (ev) => {
        if (ev.shiftKey && state.lastCheckedIdx !== null) {
          const [lo, hi] = [Math.min(state.lastCheckedIdx, idx), Math.max(state.lastCheckedIdx, idx)];
          const allCbs = tbody.querySelectorAll(".col-row-cb");
          for (let i = lo; i <= hi; i++) {
            const rowId = state.collectionItems[i].id;
            if (cb.checked) state.selectedScanIds.add(rowId);
            else state.selectedScanIds.delete(rowId);
            if (allCbs[i]) allCbs[i].checked = cb.checked;
          }
        } else {
          if (cb.checked) state.selectedScanIds.add(s.id);
          else state.selectedScanIds.delete(s.id);
        }
        state.lastCheckedIdx = idx;
        updateCollectionBulkBar();
      });
      tr.querySelector(".col-fix").addEventListener("click", () => openReassignModal(s));
      tr.querySelector(".col-add-binder").addEventListener("click", () => addScanIdToActiveBinder(s.id, s.finish));
      tr.querySelector(".col-del").addEventListener("click", async () => {
        const delBtn = tr.querySelector(".col-del");
        delBtn.disabled = true;
        state.suppressCollectionReload = true;
        try {
          await api(`/api/collection/${s.id}`, { method: "DELETE" });
          tr.remove();
          state.selectedScanIds.delete(s.id);
          state.collectionItems = state.collectionItems.filter((item) => item.id !== s.id);
          updateCollectionBulkBar();
          await refreshStatus();
          showToast(`Deleted ${s.name}`);
        } catch (err) {
          delBtn.disabled = false;
          showToast("Delete failed: " + err.message);
        } finally {
          state.suppressCollectionReload = false;
        }
      });
      tbody.appendChild(tr);
    });
    updateCollectionBulkBar();
  }

  function formatControlValue(ctrl, val) {
    const n = Number(val);
    if (ctrl.name === "exposure_auto" && ctrl.kind === "menu") {
      if (n === 1) return "1 (Manual)";
      if (n === 3) return "3 (Auto)";
    }
    if (ctrl.name === "focus_auto" || ctrl.name === "white_balance_auto") {
      return n === 0 ? "0 (Manual)" : "1 (Auto)";
    }
    return String(n);
  }

  async function loadCameraControls() {
    const data = await api("/api/camera/controls");
    const box = $("camera-controls-list");
    box.innerHTML = "";
    if (!data.controls.length) {
      box.innerHTML = '<div class="empty-state">No adjustable V4L2/OpenCV controls detected on this camera.</div>';
      return;
    }
    data.controls.forEach((c) => {
      const row = document.createElement("div");
      row.className = "ctrl-row";
      row.innerHTML = `
        <div class="ctrl-row-top">
          <label>${escapeHtml(c.name)}</label>
          <span class="val-label">${escapeHtml(formatControlValue(c, c.value))}</span>
        </div>
        <input type="range" min="${Number(c.min_value)}" max="${Number(c.max_value)}" step="${Number(c.step || 1)}" value="${Number(c.value)}" />
      `;
      const input = row.querySelector("input");
      const valLabel = row.querySelector(".val-label");
      input.addEventListener("input", () => { valLabel.textContent = formatControlValue(c, input.value); });
      input.addEventListener("change", async () => {
        await api("/api/camera/controls", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: c.name, value: Number(input.value) }),
        });
      });
      box.appendChild(row);
    });
  }

  // Controls & events
  $("game-select").addEventListener("change", async (e) => {
    await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ active_game: e.target.value }),
    });
    showToast(`Game switched to ${e.target.value.toUpperCase()}`);
    refreshStatus();
  });

  $("session-select").addEventListener("change", async (e) => {
    const sid = Number(e.target.value);
    state.activeSessionId = sid;
    state.lastScan = null;
    state.lastReview = null;
    await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ active_session_id: sid }),
    });
    await refreshStatus();
    await hydrateLatestScan();
    if (state.activeTab === "collection") loadCollection();
  });

  $("new-session-btn").addEventListener("click", async () => {
    const name = prompt("New scan session name:", "Box " + new Date().toLocaleDateString());
    if (!name) return;
    const created = await api("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, game_id: state.activeGame }),
    });
    state.activeSessionId = created.id;
    state.lastScan = null;
    state.lastReview = null;
    await loadSessions();
    await refreshStatus();
    await hydrateLatestScan();
    if (state.activeTab === "collection") loadCollection();
    showToast(`Switched to clean session "${name}"`);
  });

  $("auto-scan-toggle").addEventListener("change", async (e) => {
    await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ auto_scan: e.target.checked }),
    });
  });

  $("roi-toggle").addEventListener("change", async (e) => {
    await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ show_roi_overlay: e.target.checked }),
    });
  });

  $("chime-toggle").addEventListener("change", (e) => {
    state.chimeEnabled = e.target.checked;
  });

  function setScanBusy(busy, message = "Scanning card...", activeBtn = null, activeLabel = null) {
    state.isBusy = Boolean(busy);
    const busyOverlay = $("scan-busy-overlay");
    const busyText = $("scan-busy-text");
    if (busyOverlay) busyOverlay.classList.toggle("hidden", !state.isBusy);
    if (busyText && message) busyText.textContent = message;

    const btnIds = [
      "frame-card-btn",
      "scan-now-btn",
      "proceed-scan-btn",
      "reframe-btn",
      "rotate-staged-btn",
      "cancel-staged-btn",
    ];
    btnIds.forEach((id) => {
      const el = $(id);
      if (!el) return;
      if (state.isBusy) {
        if (!el.dataset.origLabel) el.dataset.origLabel = el.textContent;
        el.disabled = true;
      } else {
        el.disabled = false;
        if (el.dataset.origLabel) {
          el.textContent = el.dataset.origLabel;
          delete el.dataset.origLabel;
        }
      }
    });
    if (state.isBusy && activeBtn && activeLabel) {
      activeBtn.textContent = activeLabel;
    }
    if (state.isBusy && $("metric-card")) {
      $("metric-card").textContent = message;
      $("metric-card").className = "pill warn";
    }
  }

  async function runFrameCard() {
    if (state.isBusy) return;
    setScanBusy(true, "Capturing & framing card...", $("frame-card-btn"), "Framing...");
    try {
      const res = await api("/api/scan/frame", { method: "POST" });
      if (!res.framed) {
        showToast(res.message || "No 63x88mm card detected inside the guide");
        return;
      }
      renderStagedFrame(res);
      showToast(res.ready ? "Card framed — click Proceed to Scan" : "Card framed — check warnings or Re-Frame");
    } catch (err) {
      showToast("Frame error: " + err.message);
    } finally {
      setScanBusy(false);
    }
  }

  async function runProceedStagedScan() {
    if (state.isBusy || !state.stagedFrame) return;
    setScanBusy(true, "Scanning & reading card (OCR)...", $("proceed-scan-btn"), "Scanning...");
    try {
      const res = await api(`/api/scan/staged/${encodeURIComponent(state.stagedFrame.stage_id)}/process`, {
        method: "POST",
      });
      renderStagedFrame(null);
      if (res.diagnostics) renderDiagnostics(res.diagnostics);
      if (res.decision === "auto_accept" && res.scan) {
        renderLastScan(res.scan);
        updateStepIndicator(3);
        hydrateLatestScan();
        showToast(`Scanned: ${res.scan.name}`);
      } else if (res.decision === "needs_review" && res.review) {
        renderLastReview(res.review);
        updateStepIndicator(3);
        showToast("Scan needs quick confirmation");
      } else if (res.decision === "no_card") {
        showToast("No card could be read from framed capture");
      }
      refreshStatus();
    } catch (err) {
      showToast("Process error: " + err.message);
    } finally {
      setScanBusy(false);
    }
  }

  $("frame-card-btn").addEventListener("click", runFrameCard);
  $("reframe-btn").addEventListener("click", runFrameCard);
  $("proceed-scan-btn").addEventListener("click", runProceedStagedScan);

  $("rotate-staged-btn").addEventListener("click", async () => {
    if (state.isBusy || !state.stagedFrame) return;
    setScanBusy(true, "Rotating preview...", $("rotate-staged-btn"), "Rotating...");
    try {
      const updated = await api(`/api/scan/staged/${encodeURIComponent(state.stagedFrame.stage_id)}/rotate`, {
        method: "POST",
      });
      renderStagedFrame(updated);
    } finally {
      setScanBusy(false);
    }
  });

  $("cancel-staged-btn").addEventListener("click", async () => {
    if (state.isBusy || !state.stagedFrame) return;
    await api(`/api/scan/staged/${encodeURIComponent(state.stagedFrame.stage_id)}`, { method: "DELETE" });
    renderStagedFrame(null);
    updateStepIndicator(1);
    showToast("Framing cleared — ready for next card");
  });

  $("staged-roi-toggle").addEventListener("change", () => {
    if (state.stagedFrame) renderStagedFrame(state.stagedFrame);
  });

  $("scan-now-btn").addEventListener("click", async () => {
    if (state.isBusy) return;
    setScanBusy(true, "Scanning & reading card (OCR)...", $("scan-now-btn"), "Scanning...");
    try {
      const res = await api("/api/scan/trigger", { method: "POST" });
      renderStagedFrame(null);
      if (res.diagnostics) renderDiagnostics(res.diagnostics);
      if (res.decision === "auto_accept" && res.scan) {
        renderLastScan(res.scan);
        updateStepIndicator(3);
        hydrateLatestScan();
        showToast(`Scanned: ${res.scan.name}`);
      } else if (res.decision === "needs_review" && res.review) {
        renderLastReview(res.review);
        updateStepIndicator(3);
        showToast("Scan needs quick confirmation");
      }
      if (res.decision === "no_card") showToast("No 63x88mm card detected in frame");
      if (res.decision === "no_frame") showToast("Camera frame unavailable");
      refreshStatus();
    } catch (err) {
      showToast("Scan error: " + err.message);
    } finally {
      setScanBusy(false);
    }
  });

  $("copy-diag-btn").addEventListener("click", async () => {
    if (!state.lastDiagnostics) {
      showToast("No scan diagnostics yet");
      return;
    }
    const text = JSON.stringify(state.lastDiagnostics, null, 2);
    try {
      await navigator.clipboard.writeText(text);
      showToast("Copied scan diagnostics JSON");
    } catch (_) {
      showToast("Select and copy from the inspector box");
    }
  });

  $("last-finish-select").addEventListener("change", async (e) => {
    if (!state.lastScan) return;
    const updated = await api(`/api/collection/${state.lastScan.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ finish: e.target.value }),
    });
    state.lastScan = updated;
    showToast(`Finish updated to ${updated.finish}`);
  });

  function closeReassignModal() {
    state.reassignScan = null;
    state.reassignSelectedCard = null;
    $("reassign-modal").classList.add("hidden");
    $("reassign-results").innerHTML = "";
    $("reassign-search").value = "";
    if ($("reassign-selected-note")) {
      $("reassign-selected-note").textContent = "";
      $("reassign-selected-note").classList.add("hidden");
    }
  }

  function openReassignModal(scan) {
    if (!scan) return;
    state.reassignScan = scan;
    state.reassignSelectedCard = null;
    $("reassign-current-name").textContent = scan.name;
    $("reassign-current-meta").textContent = `Currently: ${(scan.game_id || "").toUpperCase()} · ${(scan.set_code || "").toUpperCase()} #${scan.collector_number || "—"} (${scan.finish || "nonfoil"} · ×${scan.quantity || 1})`;
    $("reassign-game").value = scan.game_id || "mtg";
    $("reassign-finish").value = scan.finish || "nonfoil";
    if ($("reassign-qty")) $("reassign-qty").value = String(Math.max(1, Number(scan.quantity || 1)));
    if ($("reassign-selected-note")) {
      $("reassign-selected-note").textContent = "";
      $("reassign-selected-note").classList.add("hidden");
    }
    if ($("reassign-save-btn")) $("reassign-save-btn").textContent = "Save Changes";
    const prevUrl = scan.image_path
      ? `/api/scans/${encodeURIComponent(scan.image_path)}`
      : cardImageUrl(scan, true);
    if (prevUrl) {
      $("reassign-img").src = prevUrl;
      $("reassign-img").classList.remove("hidden");
    } else {
      $("reassign-img").classList.add("hidden");
    }
    $("reassign-results").innerHTML = '<p class="subtle">Edit finish/quantity above and click <strong>Save Changes</strong>, or search below to pick a different card.</p>';
    $("reassign-search").value = "";
    $("reassign-modal").classList.remove("hidden");
    $("reassign-search").focus();
  }

  async function saveReassignModal() {
    const scan = state.reassignScan;
    if (!scan) return;
    const fin = $("reassign-finish").value || "nonfoil";
    const qty = Math.max(1, Number($("reassign-qty") ? $("reassign-qty").value : (scan.quantity || 1)));
    const saveBtn = $("reassign-save-btn");
    if (saveBtn) saveBtn.disabled = true;
    try {
      let updated;
      if (state.reassignSelectedCard) {
        const c = state.reassignSelectedCard;
        updated = await api(`/api/collection/${scan.id}/reassign`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            game_id: c.game_id,
            printing_id: c.printing_id,
            finish: fin,
            quantity: qty,
          }),
        });
        showToast(
          updated.training_sample_saved
            ? `Saved as ${updated.name} & captured training sample!`
            : `Saved as ${updated.name}`
        );
      } else {
        updated = await api(`/api/collection/${scan.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ finish: fin, quantity: qty }),
        });
        showToast(`Saved changes to ${updated.name}`);
      }
      closeReassignModal();
      if (state.lastScan && state.lastScan.id === updated.id) {
        renderLastScan(updated);
      }
      await hydrateLatestScan();
      if (state.activeTab === "collection") await loadCollection();
      refreshStatus();
    } catch (err) {
      showToast("Save failed: " + err.message);
    } finally {
      if (saveBtn) saveBtn.disabled = false;
    }
  }

  async function runReassignSearch() {
    if (!state.reassignScan) return;
    const q = $("reassign-search").value.trim();
    const box = $("reassign-results");
    if (q.length < 2) {
      box.innerHTML = '<p class="subtle">Edit finish/quantity above and click <strong>Save Changes</strong>, or type at least 2 characters to search the catalog...</p>';
      return;
    }
    const gid = $("reassign-game").value || "mtg";
    const res = await api(`/api/catalog/search?game_id=${encodeURIComponent(gid)}&q=${encodeURIComponent(q)}&limit=15`);
    box.innerHTML = "";
    if (!res.items.length) {
      box.innerHTML = '<p class="subtle">No matching cards found in catalog.</p>';
      return;
    }
    res.items.forEach((c) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "btn cand-btn";
      if (
        state.reassignSelectedCard &&
        state.reassignSelectedCard.game_id === c.game_id &&
        state.reassignSelectedCard.printing_id === c.printing_id
      ) {
        b.classList.add("selected");
      }
      const price = c.price_usd != null ? ` · $${Number(c.price_usd).toFixed(2)}` : "";
      b.innerHTML = `<span>${escapeHtml(c.name)} (${escapeHtml((c.set_code || "").toUpperCase())} #${escapeHtml(c.collector_number)})</span><span>${escapeHtml(c.set_name || "")}${escapeHtml(price)}</span>`;
      b.addEventListener("click", () => {
        state.reassignSelectedCard = c;
        box.querySelectorAll(".cand-btn").forEach((el) => el.classList.remove("selected"));
        b.classList.add("selected");
        if ($("reassign-selected-note")) {
          $("reassign-selected-note").textContent = `Selected replacement: ${c.name} (${(c.set_code || "").toUpperCase()} #${c.collector_number || "—"}) — click Save Changes to apply.`;
          $("reassign-selected-note").classList.remove("hidden");
        }
        if ($("reassign-save-btn")) $("reassign-save-btn").textContent = "Save Changes";
        if (!state.reassignScan.image_path && c.image_uri) {
          $("reassign-img").src = c.image_uri.replace("/small/", "/normal/");
          $("reassign-img").classList.remove("hidden");
        }
      });
      box.appendChild(b);
    });
  }

  async function reopenScanToReview(scan) {
    if (!scan) return;
    const review = await api(`/api/collection/${scan.id}/reopen-review`, { method: "POST" });
    closeReassignModal();
    if (state.lastScan && state.lastScan.id === scan.id) {
      state.lastScan = null;
    }
    renderLastReview(review);
    showToast(`Moved "${scan.name}" back to Review Queue`);
    await hydrateLatestScan();
    if (state.activeTab === "collection") loadCollection();
    if (state.activeTab === "review") loadReview();
    refreshStatus();
  }

  $("last-fix-btn").addEventListener("click", () => openReassignModal(state.lastScan));
  $("last-reopen-btn").addEventListener("click", () => reopenScanToReview(state.lastScan));
  $("reassign-close-btn").addEventListener("click", closeReassignModal);
  $("reassign-cancel-btn").addEventListener("click", closeReassignModal);
  $("reassign-save-btn").addEventListener("click", saveReassignModal);
  $("reassign-qty-dec").addEventListener("click", () => {
    $("reassign-qty").value = Math.max(1, Number($("reassign-qty").value || 1) - 1);
  });
  $("reassign-qty-inc").addEventListener("click", () => {
    $("reassign-qty").value = Math.max(1, Number($("reassign-qty").value || 1) + 1);
  });
  $("reassign-search").addEventListener("input", runReassignSearch);
  $("reassign-game").addEventListener("change", runReassignSearch);
  $("reassign-reopen-btn").addEventListener("click", () => reopenScanToReview(state.reassignScan));

  $("last-save-sample-btn").addEventListener("click", async () => {
    if (!state.lastScan) return;
    try {
      await api(`/api/collection/${state.lastScan.id}/save-sample`, { method: "POST" });
      showToast(`Saved lossless training bundle for ${state.lastScan.name}`);
      refreshStatus();
    } catch (err) {
      showToast("Save sample failed: " + err.message);
    }
  });

  function syncActiveBinderId(bid) {
    state.activeBinderId = Number(bid);
    localStorage.setItem("ventuno_active_binder_id", String(state.activeBinderId));
    ["last-binder-select", "last-review-binder-select", "col-binder-select", "binder-select"].forEach((selId) => {
      if ($(selId)) $(selId).value = String(state.activeBinderId);
    });
    updateBinderExportLinks();
  }

  $("last-binder-select").addEventListener("change", (e) => syncActiveBinderId(e.target.value));
  $("last-review-binder-select").addEventListener("change", (e) => syncActiveBinderId(e.target.value));
  $("col-binder-select").addEventListener("change", (e) => syncActiveBinderId(e.target.value));
  $("col-new-binder-btn").addEventListener("click", promptCreateBinder);

  $("last-add-binder-btn").addEventListener("click", async () => {
    if (!state.lastScan) return;
    const fin = $("last-finish-select") ? $("last-finish-select").value : state.lastScan.finish;
    try {
      await addScanIdToActiveBinder(state.lastScan.id, fin);
    } catch (err) {
      showToast("Add to binder failed: " + err.message);
    }
  });

  $("last-view-binder-btn").addEventListener("click", () => switchToTab("binders"));
  $("last-new-binder-btn").addEventListener("click", promptCreateBinder);
  $("last-review-new-binder-btn").addEventListener("click", promptCreateBinder);
  $("new-binder-btn").addEventListener("click", promptCreateBinder);
  $("edit-binder-btn").addEventListener("click", openEditBinderModal);
  $("edit-binder-close-btn").addEventListener("click", closeEditBinderModal);
  $("edit-binder-cancel-btn").addEventListener("click", closeEditBinderModal);

  $("edit-binder-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.activeBinderId) return;
    await api(`/api/binders/${state.activeBinderId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: $("edit-binder-name").value.trim(),
        kind: $("edit-binder-kind").value,
        game_id: $("edit-binder-game").value,
        description: $("edit-binder-desc").value.trim(),
      }),
    });
    closeEditBinderModal();
    await loadBinders(true);
    showToast("Binder updated");
  });

  $("bitem-close-btn").addEventListener("click", closeBinderItemModal);
  $("bitem-cancel-btn").addEventListener("click", closeBinderItemModal);
  $("bitem-qty-dec").addEventListener("click", () => {
    $("bitem-qty").value = Math.max(1, Number($("bitem-qty").value || 1) - 1);
  });
  $("bitem-qty-inc").addEventListener("click", () => {
    $("bitem-qty").value = Math.max(1, Number($("bitem-qty").value || 1) + 1);
  });

  $("bitem-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const item = state.activeBinderItem;
    if (!item) return;
    const qty = Math.max(1, Number($("bitem-qty").value || 1));
    const fin = $("bitem-finish").value || "nonfoil";
    const notes = $("bitem-notes").value.trim();
    const targetBinderId = Number($("bitem-move-binder").value);

    const updated = await api(`/api/binders/items/${item.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ quantity: qty, finish: fin, notes }),
    });
    if (targetBinderId && targetBinderId !== updated.binder_id) {
      await api(`/api/binders/items/${updated.id}/move`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_binder_id: targetBinderId }),
      });
      showToast(`Saved & moved ${item.name} to another binder`);
    } else {
      showToast(`Saved changes to ${item.name}`);
    }
    closeBinderItemModal();
    await loadBinders(true);
    refreshStatus();
  });

  $("bitem-delete-btn").addEventListener("click", async () => {
    const item = state.activeBinderItem;
    if (!item) return;
    await api(`/api/binders/items/${item.id}`, { method: "DELETE" });
    closeBinderItemModal();
    await loadBinders(true);
    refreshStatus();
    showToast(`Removed ${item.name} from binder`);
  });

  $("last-review-search").addEventListener("input", async () => {
    if (!state.lastReview) return;
    const q = $("last-review-search").value.trim();
    const box = $("last-review-search-results");
    if (q.length < 2) { box.innerHTML = ""; return; }
    const gid = state.lastReview.game_id || "mtg";
    const res = await api(`/api/catalog/search?game_id=${encodeURIComponent(gid)}&q=${encodeURIComponent(q)}&limit=8`);
    box.innerHTML = "";
    res.items.forEach((c) => {
      const b = document.createElement("button");
      b.className = "btn cand-btn";
      b.innerHTML = `<span>Confirm: ${escapeHtml(c.name)} (${escapeHtml((c.set_code || "").toUpperCase())} #${escapeHtml(c.collector_number)})</span><span>${escapeHtml(c.set_name || "")}</span>`;
      b.addEventListener("click", () => {
        const fin = $("last-review-finish").value || "nonfoil";
        const addToBinder = $("last-review-add-binder") && $("last-review-add-binder").checked;
        const bid = addToBinder ? state.activeBinderId : null;
        resolveReview(state.lastReview.id, c.game_id, c.printing_id, fin, bid);
      });
      box.appendChild(b);
    });
  });

  $("binder-quick-add").addEventListener("input", async () => {
    const q = $("binder-quick-add").value.trim();
    const box = $("binder-quick-results");
    if (q.length < 2) { box.innerHTML = ""; return; }
    const gid = $("binder-quick-game").value || "mtg";
    const res = await api(`/api/catalog/search?game_id=${encodeURIComponent(gid)}&q=${encodeURIComponent(q)}&limit=8`);
    box.innerHTML = "";
    res.items.forEach((c) => {
      const b = document.createElement("button");
      b.className = "btn cand-btn";
      b.innerHTML = `<span>+ Add: ${escapeHtml(c.name)} (${escapeHtml((c.set_code || "").toUpperCase())} #${escapeHtml(c.collector_number)})</span><span>${escapeHtml(c.set_name || "")}</span>`;
      b.addEventListener("click", async () => {
        if (!state.activeBinderId) await loadBinders(false);
        const fin = $("binder-quick-finish").value || "nonfoil";
        const added = await api(`/api/binders/${state.activeBinderId}/items/from-card`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ game_id: c.game_id, printing_id: c.printing_id, quantity: 1, finish: fin }),
        });
        showToast(`Added ${added.item.name} to "${added.binder ? added.binder.name : "Binder"}" (×${added.item.quantity})`);
        $("binder-quick-add").value = "";
        box.innerHTML = "";
        await loadBinders(true);
        refreshStatus();
      });
      box.appendChild(b);
    });
  });

  $("binder-select").addEventListener("change", async (e) => {
    syncActiveBinderId(e.target.value);
    await loadBinderItems();
  });

  $("delete-binder-btn").addEventListener("click", async () => {
    if (!state.activeBinderId) return;
    const cur = state.binders.find((b) => b.id === state.activeBinderId);
    if (!confirm(`Delete binder "${cur ? cur.name : state.activeBinderId}" and remove its entries?`)) return;
    await api(`/api/binders/${state.activeBinderId}`, { method: "DELETE" });
    state.activeBinderId = null;
    await loadBinders(true);
    showToast("Binder deleted");
  });

  $("binder-search").addEventListener("input", loadBinderItems);
  $("binder-game-filter").addEventListener("change", loadBinderItems);
  if ($("binder-sort")) {
    $("binder-sort").value = state.binderSort;
    $("binder-sort").addEventListener("change", (e) => {
      state.binderSort = e.target.value;
      localStorage.setItem("ventuno_binder_sort", state.binderSort);
      renderBinderItemsView();
    });
  }
  if ($("binder-color-mode")) {
    $("binder-color-mode").addEventListener("change", (e) => {
      state.binderColorMode = e.target.value;
      renderBinderItemsView();
    });
  }
  if ($("binder-color-bar")) {
    $("binder-color-bar").querySelectorAll(".mana-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const c = btn.dataset.color;
        if (c === "ALL") {
          state.binderColors.clear();
        } else if (state.binderColors.has(c)) {
          state.binderColors.delete(c);
        } else {
          state.binderColors.add(c);
        }
        updateManaColorButtonsUI();
        renderBinderItemsView();
      });
    });
  }
  $("binder-view-toggle").addEventListener("click", () => {
    state.binderView = state.binderView === "grid" ? "table" : "grid";
    $("binder-grid").classList.toggle("hidden", state.binderView !== "grid");
    $("binder-table-wrap").classList.toggle("hidden", state.binderView !== "table");
    $("binder-view-toggle").textContent = state.binderView === "grid" ? "Table View" : "Binder Grid";
  });

  $("last-review-discard-btn").addEventListener("click", async () => {
    if (!state.lastReview) return;
    await api(`/api/review/${state.lastReview.id}/discard`, { method: "POST" });
    state.lastReview = null;
    $("last-review-body").classList.add("hidden");
    showToast("Review item discarded");
    await hydrateLatestScan();
    refreshStatus();
  });

  $("last-undo-btn").addEventListener("click", async () => {
    if (!state.lastScan) return;
    await api(`/api/collection/${state.lastScan.id}`, { method: "DELETE" });
    showToast(`Removed ${state.lastScan.name}`);
    state.lastScan = null;
    await hydrateLatestScan();
    refreshStatus();
  });

  $("refresh-review-btn").addEventListener("click", loadReview);
  $("col-search").addEventListener("input", loadCollection);
  $("col-game-filter").addEventListener("change", loadCollection);
  $("col-session-filter").addEventListener("change", loadCollection);
  $("col-sort").addEventListener("change", loadCollection);

  $("col-select-all").addEventListener("change", (e) => {
    const checked = e.target.checked;
    state.selectedScanIds.clear();
    if (checked) {
      state.collectionItems.forEach((s) => state.selectedScanIds.add(s.id));
    }
    document.querySelectorAll("#collection-tbody .col-row-cb").forEach((cb) => {
      cb.checked = checked;
    });
    updateCollectionBulkBar();
  });

  $("col-bulk-del-btn").addEventListener("click", async () => {
    const ids = [...state.selectedScanIds];
    if (!ids.length) return;
    if (!confirm(`Delete ${ids.length} selected scan${ids.length === 1 ? "" : "s"}?`)) return;
    try {
      const res = await api("/api/collection/bulk-delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids }),
      });
      state.selectedScanIds.clear();
      showToast(`Deleted ${res.deleted} scans`);
      await loadCollection();
      await refreshStatus();
    } catch (err) {
      showToast("Bulk delete failed: " + err.message);
    }
  });

  $("col-bulk-binder-btn").addEventListener("click", async () => {
    const ids = [...state.selectedScanIds];
    if (!ids.length) return;
    const chosenId = $("col-binder-select") && $("col-binder-select").value
      ? Number($("col-binder-select").value)
      : state.activeBinderId;
    if (!chosenId) await loadBinders(false);
    const targetBinderId = chosenId || state.activeBinderId;
    if (!targetBinderId) return;
    try {
      const res = await api("/api/collection/bulk-add-binder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids, binder_id: targetBinderId }),
      });
      state.selectedScanIds.clear();
      showToast(`Added ${res.added} scan${res.added === 1 ? "" : "s"} to "${res.binder ? res.binder.name : "Binder"}"`);
      await loadBinders(false);
      await loadCollection();
      await refreshStatus();
    } catch (err) {
      showToast("Bulk add failed: " + err.message);
    }
  });

  $("col-dedup-btn").addEventListener("click", async () => {
    const scope = $("col-session-filter") ? $("col-session-filter").value : "active";
    const sessionId = scope === "active" ? state.activeSessionId : null;
    if (!confirm("Remove duplicate scans (keeping the newest scan of each card + finish)?")) return;
    try {
      const res = await api("/api/collection/deduplicate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
      state.selectedScanIds.clear();
      showToast(res.removed ? `Removed ${res.removed} duplicate scan${res.removed === 1 ? "" : "s"}` : "No duplicate scans found");
      await loadCollection();
      await refreshStatus();
    } catch (err) {
      showToast("Deduplicate failed: " + err.message);
    }
  });

  $("col-clear-older-btn").addEventListener("click", async () => {
    const scope = $("col-session-filter") ? $("col-session-filter").value : "active";
    const sessionId = scope === "active" ? state.activeSessionId : null;
    const g = $("col-game-filter").value || null;
    const startOfToday = new Date();
    startOfToday.setHours(0, 0, 0, 0);
    const beforeIso = startOfToday.toISOString();
    if (!confirm("Delete all scans recorded before today in the current scope? (Your Binders will NOT be affected.)")) return;
    try {
      const res = await api("/api/collection/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, game_id: g, before_iso: beforeIso }),
      });
      state.selectedScanIds.clear();
      showToast(`Cleared ${res.removed} older scan${res.removed === 1 ? "" : "s"}`);
      await loadCollection();
      await refreshStatus();
    } catch (err) {
      showToast("Clear older failed: " + err.message);
    }
  });

  $("col-clear-all-btn").addEventListener("click", async () => {
    const scope = $("col-session-filter") ? $("col-session-filter").value : "active";
    const sessionId = scope === "active" ? state.activeSessionId : null;
    const g = $("col-game-filter").value || null;
    const label = scope === "active" ? "this active session" : "ALL sessions";
    if (!confirm(`Clear ALL scanned rows in ${label}? (Cards already saved in your Binders are kept safe.)`)) return;
    try {
      const res = await api("/api/collection/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, game_id: g }),
      });
      state.selectedScanIds.clear();
      showToast(`Cleared ${res.removed} scans`);
      await loadCollection();
      await refreshStatus();
    } catch (err) {
      showToast("Clear failed: " + err.message);
    }
  });

  $("banner-sync-btn").addEventListener("click", async () => {
    const gid = state.activeGame === "auto" ? "mtg" : state.activeGame;
    const btn = $("banner-sync-btn");
    btn.disabled = true;
    btn.textContent = `Syncing ${gid.toUpperCase()}...`;
    try {
      const res = await api("/api/catalog/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ game_id: gid }),
      });
      showToast(`Synced ${res.upserted.toLocaleString()} ${gid.toUpperCase()} cards!`);
      await refreshStatus();
    } catch (err) {
      showToast("Sync failed: " + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Sync Catalog Now";
    }
  });

  $("lock-manual-btn").addEventListener("click", async () => {
    try {
      const res = await api("/api/camera/lock-manual", { method: "POST" });
      showToast(`Locked manual focus & exposure (${res.path})`);
      await loadCameraControls();
    } catch (err) {
      showToast("Lock failed: " + err.message);
    }
  });

  $("save-profile-btn").addEventListener("click", async () => {
    const res = await api("/api/camera/profile/save", { method: "POST" });
    showToast(`Saved camera profile to ${res.path}`);
  });

  $("prune-scans-btn").addEventListener("click", async () => {
    if (!confirm("Delete old local webcam scan images from data/scans/? (Pending Review photos and Calibration samples are kept, and accepted cards use online artwork.)")) return;
    try {
      const res = await api("/api/storage/prune-scans", { method: "POST" });
      showToast(`Pruned ${res.deleted_files} file(s), freed ${res.freed_mb} MB`);
      refreshStatus();
    } catch (err) {
      showToast("Prune failed: " + err.message);
    }
  });

  document.querySelectorAll("[data-led-test]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const action = btn.dataset.ledTest;
      try {
        const res = await api("/api/hardware/leds/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action }),
        });
        showToast(
          res.ok
            ? `Ventuno LED test sent: ${action}`
            : `LED command queued (${action}) — flash sketch & ensure arduino-router is running on Ventuno Q`
        );
        refreshStatus();
      } catch (err) {
        showToast("LED test failed: " + err.message);
      }
    });
  });

  $("ts-copy-btn").addEventListener("click", async () => {
    const url = $("ts-copy-btn").dataset.url;
    if (!url) return;
    try {
      await navigator.clipboard.writeText(url);
      showToast("Copied Tailscale HTTPS URL");
    } catch (_) {
      showToast(url);
    }
  });

  $("cal-sample-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await api("/api/calibrate/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        game_id: state.activeGame === "auto" ? "mtg" : state.activeGame,
        expected_name: $("cal-name").value.trim(),
        expected_set: $("cal-set").value.trim(),
        expected_collector: $("cal-col").value.trim(),
      }),
    });
    showToast(`Lossless training bundle saved (${res.burst_frames_used || 1}-frame burst)`);
    $("cal-sample-form").reset();
    refreshStatus();
  });

  $("run-bench-btn").addEventListener("click", async () => {
    $("bench-output").textContent = "Running calibration benchmark...";
    const gid = state.activeGame === "auto" ? "mtg" : state.activeGame;
    const rep = await api("/api/calibrate/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ game_id: gid }),
    });
    const rows = (rep.samples || [])
      .map((s) => `[${s.printing_ok ? "OK" : s.name_ok ? "NAME" : "MISS"}] ${s.expected_name} -> ${s.predicted_name || "none"} (${Math.round(s.confidence * 100)}%, ${s.reason}) | OCR: ${s.raw_ocr}`)
      .join("\n");
    $("bench-output").textContent =
      `Game: ${rep.game_id} | Accuracy: ${rep.name_correct}/${rep.total} (${(rep.accuracy * 100).toFixed(1)}%) | Avg: ${rep.avg_latency_ms} ms\n\n` +
      (rows || "No saved samples yet.");
  });

  document.querySelectorAll("[data-sync]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const gid = btn.dataset.sync;
      $("sync-status").textContent = `Syncing ${gid.toUpperCase()} catalog...`;
      try {
        const res = await api("/api/catalog/sync", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ game_id: gid }),
        });
        $("sync-status").textContent = `Synced ${res.upserted.toLocaleString()} ${gid.toUpperCase()} cards.`;
        refreshStatus();
      } catch (err) {
        $("sync-status").textContent = `Sync failed: ${err.message}`;
      }
    });
  });

  $("import-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = $("import-file");
    if (!fileInput.files.length) return;
    const fd = new FormData();
    fd.append("game_id", $("import-game").value);
    fd.append("file", fileInput.files[0]);
    try {
      const res = await api("/api/catalog/import", { method: "POST", body: fd });
      $("sync-status").textContent = `Imported ${res.imported} cards into ${res.game_id.toUpperCase()}.`;
      refreshStatus();
    } catch (err) {
      $("sync-status").textContent = `Import failed: ${err.message}`;
    }
  });

  // WebSocket live updates
  function connectWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/events`);
    ws.onopen = () => $("ws-dot").classList.add("live");
    ws.onclose = () => {
      $("ws-dot").classList.remove("live");
      setTimeout(connectWs, 2000);
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.diagnostics) renderDiagnostics(msg.diagnostics);
      if (msg.type === "scan_accepted" && msg.scan) {
        renderLastScan(msg.scan);
        prependRecent(`${msg.scan.name} (${(msg.scan.set_code || "").toUpperCase()})`, `${Math.round((msg.scan.confidence || 0) * 100)}%`, true);
        playChime(true);
        if (state.activeTab === "collection") loadCollection();
        refreshStatus();
      } else if (msg.type === "scan_review" && msg.review) {
        renderLastReview(msg.review);
        prependRecent(`Review: ${msg.review.raw_ocr_text || msg.review.reason}`, "REVIEW", false);
        playChime(false);
        showToast("Needs confirmation — pick the right card on the Scan or Review tab");
        if (state.activeTab === "review") loadReview();
        refreshStatus();
      }
    };
  }

  // Keyboard shortcuts: Space to Frame (or Proceed if already framed), Enter to Proceed, Escape to Cancel
  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement ? document.activeElement.tagName : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (state.activeTab !== "scan" || state.isBusy) return;
    if (e.code === "Space") {
      e.preventDefault();
      if (state.stagedFrame) {
        $("proceed-scan-btn").click();
      } else {
        $("frame-card-btn").click();
      }
    } else if (e.code === "Enter" && state.stagedFrame) {
      e.preventDefault();
      $("proceed-scan-btn").click();
    } else if (e.code === "Escape" && state.stagedFrame) {
      e.preventDefault();
      $("cancel-staged-btn").click();
    }
  });

  (async function init() {
    await loadSessions();
    await loadBinders(false);
    await refreshStatus();
    await hydrateLatestScan();
    connectWs();
    setInterval(refreshStatus, 2500);
  })();
})();

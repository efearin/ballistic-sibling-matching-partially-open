// =============================================================================
// DURUM YÖNETİMİ
// =============================================================================
const state = {
  maxRank: 1,
  maxCrowdn: 0,
  crowdn: 0,
  rankStats: { min: 1, max: 1, all_values: [], hist_counts: [], hist_edges: [] },
  meanStats: {
    enabled: false,
    min: 0,
    max: 1,
    all_values: [],
    hist_counts: [],
    hist_edges: [],
    total_valid: 0,
  },
  rows: [],
  selectedRow: null,
  alpha: 0.65,
  topK: 10,
  showGlobal: false,
  sortKey: null,
  sortDir: "asc",
};

// =============================================================================
// 1. BAĞIMSIZ ZOOM & PAN GÖRSEL DENETLEYİCİSİ (+ ÇİFT YÖNLÜ PATCH HOVER)
// =============================================================================
class IndependentImageViewer {
  constructor(viewportId, stageId, baseImgId, hmImgId, patchBoxId, emptyId, zoomLabelId, resetBtnId) {
    this.viewport = document.getElementById(viewportId);
    this.stage = document.getElementById(stageId);
    this.baseImg = document.getElementById(baseImgId);
    this.hmImg = document.getElementById(hmImgId);
    this.patchBox = document.getElementById(patchBoxId);
    this.emptyEl = document.getElementById(emptyId);
    this.zoomLabel = document.getElementById(zoomLabelId);
    this.resetBtn = document.getElementById(resetBtnId);

    this.scale = 1;
    this.tx = 0;
    this.ty = 0;
    this.imgW = 0;
    this.imgH = 0;
    this.gridNY = 0;
    this.gridNX = 0;
    this.activeRC = null;
    this.isDragging = false;
    this.dragStartX = 0;
    this.dragStartY = 0;
    this.hasImage = false;
    this.linkedScatter = null;

    this._bindEvents();
  }

  setLinkedScatter(scatterPanel) {
    this.linkedScatter = scatterPanel;
  }

  setGrid(nY, nX) {
    this.gridNY = nY || 0;
    this.gridNX = nX || 0;
  }

  _bindEvents() {
    // Tekerlek ile imleç merkezli bağımsız zoom
    this.viewport.addEventListener(
      "wheel",
      (e) => {
        if (!this.hasImage) return;
        e.preventDefault();
        const rect = this.viewport.getBoundingClientRect();
        const mouseX = e.clientX - rect.left;
        const mouseY = e.clientY - rect.top;

        const zoomFactor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        const newScale = Math.min(25, Math.max(0.15, this.scale * zoomFactor));
        const ratio = newScale / this.scale;

        this.tx = mouseX - (mouseX - this.tx) * ratio;
        this.ty = mouseY - (mouseY - this.ty) * ratio;
        this.scale = newScale;
        this.applyTransform();
      },
      { passive: false }
    );

    // Sürükleme başlat
    this.viewport.addEventListener("mousedown", (e) => {
      if (!this.hasImage || e.button !== 0) return;
      this.isDragging = true;
      this.dragStartX = e.clientX - this.tx;
      this.dragStartY = e.clientY - this.ty;
    });

    // Görsel üzerinde gezerken ilgili yamayı bul -> görsel üstünde işaret ÇIKARMA, sadece alttaki PCA'da yak
    this.viewport.addEventListener("mousemove", (e) => {
      if (!this.hasImage || this.isDragging || !this.gridNY || !this.gridNX) return;
      const rect = this.viewport.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      const imgX = (mouseX - this.tx) / this.scale;
      const imgY = (mouseY - this.ty) / this.scale;

      if (imgX >= 0 && imgX < this.imgW && imgY >= 0 && imgY < this.imgH) {
        const c = Math.min(this.gridNX - 1, Math.max(0, Math.floor((imgX / this.imgW) * this.gridNX)));
        const r = Math.min(this.gridNY - 1, Math.max(0, Math.floor((imgY / this.imgH) * this.gridNY)));

        if (!this.activeRC || this.activeRC[0] !== r || this.activeRC[1] !== c) {
          this.activeRC = [r, c];
          this.highlightPatch(null, null, null, null);
          if (this.linkedScatter) {
            this.linkedScatter.highlightByRC(r, c);
          }
        }
      } else if (this.activeRC) {
        this.activeRC = null;
        if (this.linkedScatter) {
          this.linkedScatter.highlightByRC(null, null);
        }
      }
    });

    this.viewport.addEventListener("mouseleave", () => {
      if (this.activeRC) {
        this.activeRC = null;
        if (this.linkedScatter) {
          this.linkedScatter.highlightByRC(null, null);
        }
      }
    });

    window.addEventListener("mousemove", (e) => {
      if (!this.isDragging) return;
      this.tx = e.clientX - this.dragStartX;
      this.ty = e.clientY - this.dragStartY;
      this.applyTransform();
    });
    window.addEventListener("mouseup", () => {
      this.isDragging = false;
    });

    this.viewport.addEventListener("dblclick", () => this.fitToViewport());
    this.resetBtn.addEventListener("click", () => this.fitToViewport());
  }

  setContent(imgB64, width, height, hmObj, alpha) {
    this.hasImage = true;
    this.imgW = width;
    this.imgH = height;
    this.activeRC = null;
    this.emptyEl.style.display = "none";
    this.stage.style.display = "block";
    this.stage.style.width = width + "px";
    this.stage.style.height = height + "px";

    this.baseImg.src = "data:image/png;base64," + imgB64;
    this.baseImg.style.width = width + "px";
    this.baseImg.style.height = height + "px";

    if (hmObj && hmObj.found) {
      this.hmImg.style.display = "block";
      this.hmImg.src = "data:image/png;base64," + hmObj.png_b64;
      this.hmImg.style.opacity = String(alpha);
      // Not: gridNY/gridNX değerini setGrid() üzerinden gerçek patch ızgarası (n_grid) belirler;
      // embedding dosyası yoksa fallback olarak hmObj.shape kullanılır.
      if ((!this.gridNY || !this.gridNX) && Array.isArray(hmObj.shape) && hmObj.shape.length === 2) {
        this.gridNY = hmObj.shape[0];
        this.gridNX = hmObj.shape[1];
      }
    } else {
      this.hmImg.style.display = "none";
      this.hmImg.removeAttribute("src");
    }

    this.highlightPatch(null, null, null, null);
    this.fitToViewport();
  }

  highlightPatch(r, c, nY, nX) {
    if (r === null || !this.hasImage || !nY || !nX) {
      this.patchBox.style.display = "none";
      return;
    }
    const y0 = Math.round((r * this.imgH) / nY);
    const y1 = Math.round(((r + 1) * this.imgH) / nY);
    const x0 = Math.round((c * this.imgW) / nX);
    const x1 = Math.round(((c + 1) * this.imgW) / nX);
    this.patchBox.style.left = x0 + "px";
    this.patchBox.style.top = y0 + "px";
    this.patchBox.style.width = Math.max(2, x1 - x0) + "px";
    this.patchBox.style.height = Math.max(2, y1 - y0) + "px";
    this.patchBox.style.borderWidth = `${1 / this.scale}px`;
    this.patchBox.style.display = "block";
  }

  setAlpha(alpha) {
    this.hmImg.style.opacity = String(alpha);
  }

  fitToViewport() {
    if (!this.hasImage || this.imgW === 0 || this.imgH === 0) return;
    const rect = this.viewport.getBoundingClientRect();
    const pad = 12;
    const scaleX = (rect.width - pad) / this.imgW;
    const scaleY = (rect.height - pad) / this.imgH;
    this.scale = Math.max(0.15, Math.min(scaleX, scaleY));
    this.tx = (rect.width - this.imgW * this.scale) / 2;
    this.ty = (rect.height - this.imgH * this.scale) / 2;
    this.applyTransform();
  }

  applyTransform() {
    this.stage.style.transform = `translate(${this.tx}px, ${this.ty}px) scale(${this.scale})`;
    this.patchBox.style.borderWidth = `${1 / this.scale}px`;
    this.zoomLabel.textContent = `${Math.round(this.scale * 100)}%`;
  }
}

const viewer1 = new IndependentImageViewer(
  "viewport1", "stage1", "baseImg1", "hmImg1", "patchBox1", "empty1", "zoomLabel1", "resetZoom1"
);
const viewer2 = new IndependentImageViewer(
  "viewport2", "stage2", "baseImg2", "hmImg2", "patchBox2", "empty2", "zoomLabel2", "resetZoom2"
);

// =============================================================================
// 2. ZOOM & PAN DESTEKLİ EMBEDDING KÜMELEME 2D PCA SCATTER DENETLEYİCİSİ
// =============================================================================
class EmbeddingScatterPanel {
  constructor(canvasId, tooltipId, varId, warnId, metricsId, zoomLabelId, resetBtnId, linkedViewer) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext("2d");
    this.tooltip = document.getElementById(tooltipId);
    this.varEl = document.getElementById(varId);
    this.warnEl = document.getElementById(warnId);
    this.metricsEl = document.getElementById(metricsId);
    this.zoomLabel = document.getElementById(zoomLabelId);
    this.resetBtn = document.getElementById(resetBtnId);
    this.linkedViewer = linkedViewer;

    this.data = null;
    this.screenPatches = [];
    this.hoveredIdx = -1;

    this.viewZoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.isDragging = false;
    this.dragStartX = 0;
    this.dragStartY = 0;

    this._bindInteractions();
    window.addEventListener("resize", () => this.draw());
  }

  _bindInteractions() {
    // Tekerlek ile imleç merkezli bağımsız yakınlaştırma / uzaklaştırma
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (!this.data || !this.data.found) return;
        e.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        const zoomFactor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
        const newZoom = Math.min(40, Math.max(0.35, this.viewZoom * zoomFactor));
        const ratio = newZoom / this.viewZoom;

        this.panX = mx - rect.width / 2 - (mx - rect.width / 2 - this.panX) * ratio;
        this.panY = my - rect.height / 2 - (my - rect.height / 2 - this.panY) * ratio;
        this.viewZoom = newZoom;
        this.zoomLabel.textContent = `${Math.round(this.viewZoom * 100)}%`;
        this.draw();
      },
      { passive: false }
    );

    // Sürükleyerek kaydırma (Pan)
    this.canvas.addEventListener("mousedown", (e) => {
      if (!this.data || !this.data.found || e.button !== 0) return;
      this.isDragging = true;
      this.dragStartX = e.clientX - this.panX;
      this.dragStartY = e.clientY - this.panY;
    });

    window.addEventListener("mousemove", (e) => {
      if (!this.isDragging) return;
      this.panX = e.clientX - this.dragStartX;
      this.panY = e.clientY - this.dragStartY;
      this.draw();
    });

    window.addEventListener("mouseup", () => {
      this.isDragging = false;
    });

    // Çift tıklama ve Sıfırla butonu
    this.canvas.addEventListener("dblclick", () => this.resetView());
    this.resetBtn.addEventListener("click", () => this.resetView());

    // Nokta üzerine gelince yukarıdaki görselde ince çerçeveyle yamayı yak
    this.canvas.addEventListener("mousemove", (e) => {
      if (this.isDragging || !this.data || !this.data.found || this.screenPatches.length === 0) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      let bestIdx = -1;
      let bestDist = 11;
      for (let i = 0; i < this.screenPatches.length; i++) {
        const sp = this.screenPatches[i];
        const d = Math.hypot(mx - sp.sx, my - sp.sy);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }

      if (bestIdx !== this.hoveredIdx) {
        this.hoveredIdx = bestIdx;
        this.draw();
      }

      if (bestIdx >= 0) {
        const pt = this.data.patch_points[bestIdx];
        const [nY, nX] = this.data.n_grid;
        this.linkedViewer.highlightPatch(pt.r, pt.c, nY, nX);
        this._showTooltipAt(bestIdx, mx, my, rect.width, rect.height);
      } else {
        this.tooltip.style.display = "none";
        this.linkedViewer.highlightPatch(null, null, null, null);
      }
    });

    this.canvas.addEventListener("mouseleave", () => {
      this.hoveredIdx = -1;
      this.tooltip.style.display = "none";
      this.linkedViewer.highlightPatch(null, null, null, null);
      this.draw();
    });
  }

  // Yukarıdaki görselde bir yamanın üzerine gelindiğinde dışarıdan çağrılır
  highlightByRC(r, c) {
    if (!this.data || !this.data.found) return;
    if (r === null || c === null) {
      if (this.hoveredIdx !== -1) {
        this.hoveredIdx = -1;
        this.tooltip.style.display = "none";
        this.draw();
      }
      return;
    }

    const idx = this.data.patch_points.findIndex((p) => p.r === r && p.c === c);
    if (idx !== this.hoveredIdx) {
      this.hoveredIdx = idx;
      this.draw();
    }

    if (idx >= 0 && this.screenPatches[idx]) {
      const rect = this.canvas.getBoundingClientRect();
      const sp = this.screenPatches[idx];
      this._showTooltipAt(idx, sp.sx, sp.sy, rect.width, rect.height);
    } else {
      this.tooltip.style.display = "none";
    }
  }

  _showTooltipAt(idx, anchorX, anchorY, boxW, boxH) {
    const pt = this.data.patch_points[idx];
    this.tooltip.innerHTML =
      `patch [${pt.r}, ${pt.c}] ${pt.is_top ? '<b style="color:#38bdf8;">(KRİTİK)</b>' : ""}<br/>` +
      `dist_diff: <b>${pt.dist_diff >= 0 ? "+" : ""}${pt.dist_diff.toFixed(5)}</b><br/>` +
      `d(orig): ${pt.d_orig.toFixed(4)} | d(hold): ${pt.d_hold.toFixed(4)}`;
    this.tooltip.style.display = "block";

    const tipW = this.tooltip.offsetWidth || 175;
    const tipH = this.tooltip.offsetHeight || 56;
    let left = anchorX + 12;
    let top = anchorY - tipH - 8;
    if (left + tipW > boxW - 4) left = Math.max(4, anchorX - tipW - 12);
    if (top < 4) top = Math.min(boxH - tipH - 4, anchorY + 12);
    this.tooltip.style.left = left + "px";
    this.tooltip.style.top = top + "px";
  }

  resetView() {
    this.viewZoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.zoomLabel.textContent = "100%";
    this.draw();
  }

  setData(payload) {
    this.data = payload;
    this.hoveredIdx = -1;
    this.tooltip.style.display = "none";
    this.linkedViewer.highlightPatch(null, null, null, null);
    if (payload && payload.found && Array.isArray(payload.n_grid)) {
      this.linkedViewer.setGrid(payload.n_grid[0], payload.n_grid[1]);
    }
    this._renderMetrics();
    this.resetView();
  }

  _renderMetrics() {
    if (!this.data || !this.data.found) {
      this.varEl.textContent = "—";
      this.warnEl.style.display = "none";
      this.metricsEl.innerHTML = `
        <div class="metric-box"><span class="m-lbl">Yön Tutarlılığı</span><span class="m-val">—</span></div>
        <div class="metric-box"><span class="m-lbl">Küme Sıkılığı</span><span class="m-val">—</span></div>
        <div class="metric-box"><span class="m-lbl">Top / Diğer Yay.</span><span class="m-val">—</span></div>
        <div class="metric-box"><span class="m-lbl">Merkez En Yakın</span><span class="m-val">—</span></div>
      `;
      return;
    }

    const m = this.data.metrics;
    const ev = m.explained_var_pct;

    // Slider maksimumunu dosyadaki gerçek toplam yama sayısına kilitle
    const topKEl = document.getElementById("topKSlider");
    if (topKEl && this.data.n_total) {
      topKEl.max = Math.max(2, this.data.n_total);
    }

    this.varEl.textContent = `PC1:${ev[0]}% PC2:${ev[1]}% | Top-${this.data.top_k_used}/${this.data.n_total} (${this.data.n_positive}+)`;
    this.warnEl.style.display = this.data.swap_warning ? "block" : "none";

    const alignVal = m.shift_alignment !== null ? m.shift_alignment.toFixed(3) : "—";
    const alignCls =
      m.shift_alignment !== null
        ? m.shift_alignment >= 0.65
          ? "good-cluster"
          : m.shift_alignment <= 0.25
          ? "scatter-high"
          : ""
        : "";

    const cohVal = m.cohesion_ratio !== null ? m.cohesion_ratio.toFixed(2) : "—";
    const cohCls =
      m.cohesion_ratio !== null
        ? m.cohesion_ratio <= 0.75
          ? "good-cluster"
          : m.cohesion_ratio >= 1.25
          ? "scatter-high"
          : ""
        : "";

    const spreadTxt =
      m.mean_pdist_non_top !== null
        ? `${m.mean_pdist_top.toFixed(3)} / ${m.mean_pdist_non_top.toFixed(3)}`
        : m.mean_pdist_top.toFixed(3);

    let nnTxt = "—";
    let nnTitle = "";
    if (m.centroid_nn) {
      const tag = m.centroid_nn.is_hold
        ? "[HOLD] "
        : m.centroid_nn.is_around
        ? "[AROUND] "
        : "";
      nnTxt = `${tag}${m.centroid_nn.id.slice(0, 8)}.. (${m.centroid_nn.dist.toFixed(3)})`;
      nnTitle = `${tag}${m.centroid_nn.id} | L2: ${m.centroid_nn.dist.toFixed(5)}`;
    }

    this.metricsEl.innerHTML = `
      <div class="metric-box" title="Kritik patch kayma vektörleri (e_i - e_orig) arası ortalama kosinüs benzerliği. +1'e yakınsa tek yöne/noktaya çökme var.">
        <span class="m-lbl">Yön Tutarlılığı (cos)</span>
        <span class="m-val ${alignCls}">${alignVal}</span>
      </div>
      <div class="metric-box" title="Kritik patch iç mesafesi / orijinale mesafe. < 0.75 dar kümelenme, > 1.25 dağılma.">
        <span class="m-lbl">Küme Sıkılığı</span>
        <span class="m-val ${cohCls}">${cohVal}</span>
      </div>
      <div class="metric-box" title="Kritik Top-K patch iç yayılımı / kritik olmayan patch iç yayılımı (ort. L2).">
        <span class="m-lbl">Top / Diğer Yay.</span>
        <span class="m-val">${spreadTxt}</span>
      </div>
      <div class="metric-box" title="${nnTitle}">
        <span class="m-lbl">Merkez En Yakın</span>
        <span class="m-val">${nnTxt}</span>
      </div>
    `;
  }

  _colorForDiff(dd, vmax) {
    const t = Math.max(-1, Math.min(1, dd / (vmax || 1e-12)));
    if (t > 0) {
      const a = 0.28 + 0.72 * t;
      const g = Math.round(130 * (1 - t));
      return `rgba(30, ${g}, 255, ${a.toFixed(2)})`;
    }
    if (t < 0) {
      const m = -t;
      const a = 0.25 + 0.70 * m;
      const g = Math.round(90 * (1 - m));
      return `rgba(255, ${g}, 40, ${a.toFixed(2)})`;
    }
    return "rgba(156, 163, 175, 0.38)";
  }

  draw() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const W = Math.max(200, Math.floor(rect.width));
    const H = Math.max(120, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    if (this.canvas.width !== W * dpr || this.canvas.height !== H * dpr) {
      this.canvas.width = W * dpr;
      this.canvas.height = H * dpr;
    }

    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    this.screenPatches = [];

    if (!this.data) {
      ctx.fillStyle = "#6e778c";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Satır seçildiğinde 2D PCA embedding uzayı burada görünür.", W / 2, H / 2 + 4);
      return;
    }

    if (!this.data.found) {
      ctx.fillStyle = "#9aa3b8";
      ctx.font = "11.5px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(this.data.reason || "Veri bulunamadı", W / 2, H / 2 - 4);
      ctx.fillStyle = "#6e778c";
      ctx.font = "10.5px monospace";
      ctx.fillText(`Beklenen: ${this.data.filename}`, W / 2, H / 2 + 14);
      return;
    }

    const d = this.data;
    const pad = 18;

    const boundPts = [...d.patch_points, d.orig, d.hold, d.centroid];
    if (state.showGlobal) {
      boundPts.push(...d.around_points, ...d.global_points);
    } else {
      boundPts.push(...d.around_points.slice(0, 2));
    }

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of boundPts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }

    const spanX = Math.max(maxX - minX, 1e-6);
    const spanY = Math.max(maxY - minY, 1e-6);
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);

    const plotW = W - 2 * pad;
    const plotH = H - 2 * pad;
    const baseScale = Math.min(plotW / (spanX * 1.16), plotH / (spanY * 1.16));
    const effScale = baseScale * this.viewZoom;

    const toSX = (x) => W / 2 + this.panX + (x - cx) * effScale;
    const toSY = (y) => H / 2 + this.panY - (y - cy) * effScale;

    ctx.strokeStyle = "#1d2331";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, toSY(0)); ctx.lineTo(W, toSY(0));
    ctx.moveTo(toSX(0), 0); ctx.lineTo(toSX(0), H);
    ctx.stroke();

    if (state.showGlobal) {
      ctx.fillStyle = "rgba(148, 163, 184, 0.26)";
      for (const gp of d.global_points) {
        const sx = toSX(gp.x), sy = toSY(gp.y);
        if (sx < -6 || sx > W + 6 || sy < -6 || sy > H + 6) continue;
        ctx.beginPath();
        ctx.arc(sx, sy, 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    for (const ap of d.around_points) {
      const sx = toSX(ap.x), sy = toSY(ap.y);
      if (sx < -12 || sx > W + 12 || sy < -12 || sy > H + 12) continue;
      ctx.fillStyle = "rgba(249, 115, 22, 0.88)";
      ctx.beginPath();
      ctx.moveTo(sx, sy - 5.5);
      ctx.lineTo(sx - 4.8, sy + 4.2);
      ctx.lineTo(sx + 4.8, sy + 4.2);
      ctx.closePath();
      ctx.fill();
    }

    const ox = toSX(d.orig.x), oy = toSY(d.orig.y);
    const centX = toSX(d.centroid.x), centY = toSY(d.centroid.y);
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.6)";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(centX, centY);
    ctx.stroke();

    const radPx = Math.max(6, d.centroid.radius * effScale);
    ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(centX, centY, radPx, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    const rBoost = Math.min(1.5, 1 + Math.log2(Math.max(1, this.viewZoom)) * 0.12);
    for (let i = 0; i < d.patch_points.length; i++) {
      const pt = d.patch_points[i];
      const sx = toSX(pt.x), sy = toSY(pt.y);
      this.screenPatches.push({ sx, sy });

      const r = (pt.is_top ? 4.8 : 3.4) * rBoost;
      ctx.fillStyle = this._colorForDiff(pt.dist_diff, d.vmax_dd);
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fill();

      if (pt.is_top) {
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
      if (i === this.hoveredIdx) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(sx, sy, r + 3.5, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(centX, centY, 5.5, 0, Math.PI * 2);
    ctx.moveTo(centX - 5.5, centY); ctx.lineTo(centX + 5.5, centY);
    ctx.moveTo(centX, centY - 5.5); ctx.lineTo(centX, centY + 5.5);
    ctx.stroke();

    const hx = toSX(d.hold.x), hy = toSY(d.hold.y);
    ctx.fillStyle = "#22c55e";
    ctx.strokeStyle = "#0b1a10";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(hx, hy - 6.5);
    ctx.lineTo(hx + 5.5, hy);
    ctx.lineTo(hx, hy + 6.5);
    ctx.lineTo(hx - 5.5, hy);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    this._drawStar(ctx, ox, oy, 5, 7.5, 3.5, "#facc15", "#1f1900");
  }

  _drawStar(ctx, cx, cy, spikes, outerR, innerR, fill, stroke) {
    let rot = (Math.PI / 2) * 3;
    const step = Math.PI / spikes;
    ctx.beginPath();
    ctx.moveTo(cx, cy - outerR);
    for (let i = 0; i < spikes; i++) {
      ctx.lineTo(cx + Math.cos(rot) * outerR, cy + Math.sin(rot) * outerR);
      rot += step;
      ctx.lineTo(cx + Math.cos(rot) * innerR, cy + Math.sin(rot) * innerR);
      rot += step;
    }
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }
}

const scatter1 = new EmbeddingScatterPanel(
  "embCanvas1", "embTooltip1", "embVar1", "swapWarn1", "embMetrics1", "embZoomLabel1", "embResetZoom1", viewer1
);
const scatter2 = new EmbeddingScatterPanel(
  "embCanvas2", "embTooltip2", "embVar2", "swapWarn2", "embMetrics2", "embZoomLabel2", "embResetZoom2", viewer2
);

viewer1.setLinkedScatter(scatter1);
viewer2.setLinkedScatter(scatter2);

// =============================================================================
// 3. DUAL-SLIDER VE ORTAK HİSTOGRAM ÇİZİM MOTORU (RANK + AROUNDMEAN)
// =============================================================================
function updateDualTrack(minInput, maxInput, trackEl) {
  const minBound = parseFloat(minInput.min);
  const maxBound = parseFloat(minInput.max);
  const vMin = parseFloat(minInput.value);
  const vMax = parseFloat(maxInput.value);
  const span = maxBound - minBound;
  if (span <= 0) {
    trackEl.style.left = "0%";
    trackEl.style.width = "100%";
    return;
  }
  const leftPct = ((vMin - minBound) / span) * 100;
  const rightPct = ((vMax - minBound) / span) * 100;
  trackEl.style.left = `${leftPct}%`;
  trackEl.style.width = `${Math.max(0, rightPct - leftPct)}%`;

  if (vMin >= maxBound - span * 0.05) {
    minInput.style.zIndex = "5";
    maxInput.style.zIndex = "4";
  } else {
    minInput.style.zIndex = "4";
    maxInput.style.zIndex = "5";
  }
}

function drawDistributionHistogram({
  canvasId,
  pctLabelId,
  countLabelId,
  legMainId,
  legRevId,
  enabled,
  disabledText,
  stats,
  selMin,
  selMax,
  mainVal,
  revVal,
  isInteger,
}) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const pctEl = document.getElementById(pctLabelId);
  const cntEl = document.getElementById(countLabelId);
  const legMain = document.getElementById(legMainId);
  const legRev = document.getElementById(legRevId);
  const fmtAxis = (v) => (isInteger ? String(Math.round(v)) : v.toFixed(3));
  const fmtVal = (v) => (isInteger ? String(Math.round(v)) : v.toFixed(4));

  if (!enabled || !stats || !stats.all_values || stats.all_values.length === 0) {
    ctx.fillStyle = "#6e778c";
    ctx.font = "11.5px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(disabledText, W / 2, H / 2 + 4);
    pctEl.textContent = "100%";
    cntEl.textContent = "tümü";
    legMain.textContent = "—";
    legRev.textContent = "—";
    return;
  }

  const padLeft = 22;
  const padRight = 22;
  const padTop = 12;
  const padBottom = 16;
  const plotW = W - padLeft - padRight;
  const plotH = H - padTop - padBottom;

  const { min: hMin, max: hMax, hist_counts: counts, hist_edges: edges, all_values: allVals } = stats;
  const span = Math.max(hMax - hMin, 1e-12);
  const xOf = (val) => padLeft + ((val - hMin) / span) * plotW;

  const eps = 1e-9;
  let insideCount = 0;
  for (const v of allVals) {
    if (v >= selMin - eps && v <= selMax + eps) insideCount++;
  }
  const pct = allVals.length > 0 ? (insideCount / allVals.length) * 100 : 0;
  pctEl.textContent = `${pct.toFixed(1)}%`;
  cntEl.textContent = `${insideCount}/${allVals.length}`;

  const xSel1 = Math.max(padLeft, Math.min(padLeft + plotW, xOf(selMin)));
  const xSel2 = Math.max(padLeft, Math.min(padLeft + plotW, xOf(selMax)));
  ctx.fillStyle = "rgba(59, 130, 246, 0.16)";
  ctx.fillRect(xSel1, padTop, Math.max(1, xSel2 - xSel1), plotH);

  const maxCount = Math.max(...counts, 1);
  for (let i = 0; i < counts.length; i++) {
    const bStart = edges[i];
    const bEnd = edges[i + 1];
    const bMid = 0.5 * (bStart + bEnd);
    const x1 = Math.max(padLeft, xOf(bStart));
    const x2 = Math.min(padLeft + plotW, xOf(bEnd));
    const barW = Math.max(1.5, x2 - x1 - 1);
    const barH = (counts[i] / maxCount) * plotH;
    const y = padTop + (plotH - barH);

    const inRange = bMid >= selMin - eps && bMid <= selMax + eps;
    ctx.fillStyle = inRange ? "#3b82f6" : "#374151";
    ctx.fillRect(x1, y, barW, barH);
  }

  ctx.strokeStyle = "#3a4256";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padLeft, padTop + plotH);
  ctx.lineTo(padLeft + plotW, padTop + plotH);
  ctx.stroke();

  ctx.fillStyle = "#8a94aa";
  ctx.font = "9.5px monospace";
  ctx.textAlign = "left";
  ctx.fillText(fmtAxis(hMin), padLeft, H - 3);
  ctx.textAlign = "right";
  ctx.fillText(fmtAxis(hMax), padLeft + plotW, H - 3);

  ctx.save();
  ctx.strokeStyle = "rgba(96, 165, 250, 0.85)";
  ctx.setLineDash([3, 3]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(xSel1, padTop); ctx.lineTo(xSel1, padTop + plotH);
  ctx.moveTo(xSel2, padTop); ctx.lineTo(xSel2, padTop + plotH);
  ctx.stroke();
  ctx.restore();

  if (mainVal !== null && mainVal !== undefined) {
    legMain.textContent = fmtVal(mainVal);
    const xM = Math.max(padLeft, Math.min(padLeft + plotW, xOf(mainVal)));
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(xM, padTop - 3);
    ctx.lineTo(xM, padTop + plotH);
    ctx.stroke();

    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.moveTo(xM, padTop - 1);
    ctx.lineTo(xM - 4, padTop - 6);
    ctx.lineTo(xM + 4, padTop - 6);
    ctx.closePath();
    ctx.fill();
  } else {
    legMain.textContent = "—";
  }

  if (revVal !== null && revVal !== undefined) {
    let xR;
    let outTag = "";
    if (revVal < hMin) {
      xR = padLeft - 12;
      outTag = " (< min)";
    } else if (revVal > hMax) {
      xR = padLeft + plotW + 12;
      outTag = " (> max)";
    } else {
      xR = xOf(revVal);
      if (revVal < selMin - eps || revVal > selMax + eps) {
        outTag = " (aralık dışı)";
      }
    }
    legRev.textContent = fmtVal(revVal) + outTag;

    ctx.save();
    ctx.strokeStyle = "#f97316";
    ctx.lineWidth = 2;
    if (revVal < hMin || revVal > hMax) ctx.setLineDash([4, 2]);
    ctx.beginPath();
    ctx.moveTo(xR, padTop - 3);
    ctx.lineTo(xR, padTop + plotH);
    ctx.stroke();

    ctx.fillStyle = "#f97316";
    ctx.beginPath();
    ctx.arc(xR, padTop - 3, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  } else {
    legRev.textContent = "—";
  }
}

function drawRankHistogram() {
  const row = state.selectedRow;
  drawDistributionHistogram({
    canvasId: "rankHistCanvas",
    pctLabelId: "rankHistPctLabel",
    countLabelId: "rankHistCountLabel",
    legMainId: "legRk",
    legRevId: "legRevRk",
    enabled: true,
    disabledText: "Rank verisi yok",
    stats: state.rankStats,
    selMin: parseInt(document.getElementById("rankMin").value, 10),
    selMax: parseInt(document.getElementById("rankMax").value, 10),
    mainVal: row ? row.rank : null,
    revVal: row ? row.reverserank : null,
    isInteger: true,
  });
}

function drawMeanHistogram() {
  const row = state.selectedRow;
  drawDistributionHistogram({
    canvasId: "meanHistCanvas",
    pctLabelId: "histPctLabel",
    countLabelId: "histCountLabel",
    legMainId: "legAm",
    legRevId: "legRam",
    enabled: state.meanStats.enabled,
    disabledText: "crowdn = 0 (Histogram ve mean filtresi kapalı)",
    stats: state.meanStats,
    selMin: parseFloat(document.getElementById("meanMin").value),
    selMax: parseFloat(document.getElementById("meanMax").value),
    mainVal: row ? row.aroundmean : null,
    revVal: row ? row.reversearoundmean : null,
    isInteger: false,
  });
}

// =============================================================================
// 4. TABLO SIRALAMA VE ÇİZİMİ
// =============================================================================
function getSortedRows() {
  if (!state.sortKey) return state.rows;
  const key = state.sortKey;
  const dir = state.sortDir === "asc" ? 1 : -1;
  const isString = key === "caseid" || key === "sister";

  return [...state.rows].sort((a, b) => {
    const va = a[key];
    const vb = b[key];
    const aEmpty = va === null || va === undefined || Number.isNaN(va);
    const bEmpty = vb === null || vb === undefined || Number.isNaN(vb);

    if (aEmpty && bEmpty) return 0;
    if (aEmpty) return 1;
    if (bEmpty) return -1;

    if (isString) return String(va).localeCompare(String(vb)) * dir;
    return (va - vb) * dir;
  });
}

function updateSortHeaders() {
  document.querySelectorAll("thead th.sortable").forEach((th) => {
    const arrow = th.querySelector(".sort-arrow");
    if (th.dataset.sort === state.sortKey) {
      th.classList.add("sort-active");
      arrow.textContent = state.sortDir === "asc" ? "▲" : "▼";
    } else {
      th.classList.remove("sort-active");
      arrow.textContent = "⇅";
    }
  });
}

function renderTable() {
  const tbody = document.getElementById("dfTableBody");
  tbody.innerHTML = "";
  const fmt = (v) => (v === null || v === undefined ? "—" : v.toFixed(4));

  for (const row of getSortedRows()) {
    const tr = document.createElement("tr");
    if (state.selectedRow && state.selectedRow.row_id === row.row_id) {
      tr.classList.add("selected");
    }
    tr.innerHTML = `
      <td class="col-id" title="${row.caseid}">${row.caseid}</td>
      <td class="col-id" title="${row.sister}">${row.sister}</td>
      <td class="col-rk">${row.rank}</td>
      <td class="col-rk">${row.reverserank}</td>
      <td class="col-mn">${fmt(row.aroundmean)}</td>
      <td class="col-mn">${fmt(row.reversearoundmean)}</td>
    `;
    tr.addEventListener("click", () => selectRow(row, tr));
    tbody.appendChild(tr);
  }
}

// =============================================================================
// 5. API ÇAĞRILARI VE ETKİLEŞİMLER
// =============================================================================
let filterTimer = null;
function scheduleFilter(delayMs = 45) {
  clearTimeout(filterTimer);
  filterTimer = setTimeout(fetchFilteredRows, delayMs);
}

let embTimer = null;
function scheduleEmbeddingRefresh(delayMs = 70) {
  clearTimeout(embTimer);
  embTimer = setTimeout(() => {
    if (state.selectedRow) fetchPairEmbeddings(state.selectedRow);
  }, delayMs);
}

async function fetchCrowdnStatsAndFilter(crowdn) {
  state.crowdn = crowdn;
  document.getElementById("crowdnLabel").textContent = String(crowdn);

  const res = await fetch(`/api/crowdn_stats?crowdn=${crowdn}`);
  const data = await res.json();
  state.meanStats = data;

  const wrap = document.getElementById("meanSliderWrap");
  const minEl = document.getElementById("meanMin");
  const maxEl = document.getElementById("meanMax");
  const revChk = document.getElementById("reverseMeanHold");

  if (!data.enabled) {
    wrap.classList.add("disabled");
    revChk.disabled = true;
    document.getElementById("meanRangeLabel").textContent = "Devre dışı (crowdn=0)";
  } else {
    wrap.classList.remove("disabled");
    revChk.disabled = false;
    const step = Math.max((data.max - data.min) / 500, 1e-6);
    minEl.min = data.min; minEl.max = data.max; minEl.step = step; minEl.value = data.min;
    maxEl.min = data.min; maxEl.max = data.max; maxEl.step = step; maxEl.value = data.max;
    updateDualTrack(minEl, maxEl, document.getElementById("meanTrackActive"));
    document.getElementById("meanRangeLabel").textContent = `${data.min.toFixed(4)} — ${data.max.toFixed(4)}`;
  }

  drawMeanHistogram();
  await fetchFilteredRows();
}

async function fetchFilteredRows() {
  const rankMin = document.getElementById("rankMin").value;
  const rankMax = document.getElementById("rankMax").value;
  const revRankHold = document.getElementById("reverseRankHold").checked ? "1" : "0";

  const params = new URLSearchParams({
    rank_min: rankMin,
    rank_max: rankMax,
    reverserankhold: revRankHold,
    crowdn: String(state.crowdn),
  });

  if (state.meanStats.enabled) {
    params.set("mean_min", document.getElementById("meanMin").value);
    params.set("mean_max", document.getElementById("meanMax").value);
    params.set("reversearoundmeanhold", document.getElementById("reverseMeanHold").checked ? "1" : "0");
  }

  const res = await fetch(`/api/filter?${params.toString()}`);
  const data = await res.json();
  state.rows = data.rows;
  document.getElementById("rowCountBadge").textContent = `${data.count} / ${data.total} satır`;

  if (state.selectedRow) {
    const match = state.rows.find((r) => r.row_id === state.selectedRow.row_id);
    if (match) state.selectedRow = match;
  }

  renderTable();
  drawRankHistogram();
  drawMeanHistogram();
}

async function fetchPairEmbeddings(row) {
  const params = new URLSearchParams({
    caseid: row.caseid,
    sister: row.sister,
    top_k: String(state.topK),
  });
  const res = await fetch(`/api/pair_embeddings?${params.toString()}`);
  const data = await res.json();
  if (data.error) return;
  scatter1.setData(data.caseid);
  scatter2.setData(data.sister);
}

async function selectRow(row, trEl) {
  state.selectedRow = row;
  document.querySelectorAll("#dfTableBody tr.selected").forEach((el) => el.classList.remove("selected"));
  if (trEl) trEl.classList.add("selected");

  drawRankHistogram();
  drawMeanHistogram();

  document.getElementById("titleCaseid").textContent = row.caseid;
  document.getElementById("titleSister").textContent = row.sister;

  // Yeni satır için eski ızgara boyutunu sıfırla
  viewer1.setGrid(0, 0);
  viewer2.setGrid(0, 0);

  const params = new URLSearchParams({ caseid: row.caseid, sister: row.sister });
  const [visRes] = await Promise.all([
    fetch(`/api/pair_visuals?${params.toString()}`),
    fetchPairEmbeddings(row),
  ]);
  const data = await visRes.json();
  if (data.error) return;

  const c = data.caseid;
  viewer1.setContent(c.img_b64, c.width, c.height, c.heatmap, state.alpha);
  if (c.heatmap.found) {
    document.getElementById("hmStatus1").textContent = `HM: ${c.heatmap.filename}`;
    document.getElementById("hmMin1").textContent = c.heatmap.min.toFixed(4);
    document.getElementById("hmMax1").textContent = c.heatmap.max.toFixed(4);
  } else {
    document.getElementById("hmStatus1").textContent = `HM yok (${c.heatmap.filename})`;
    document.getElementById("hmMin1").textContent = "-";
    document.getElementById("hmMax1").textContent = "+";
  }

  const s = data.sister;
  viewer2.setContent(s.img_b64, s.width, s.height, s.heatmap, state.alpha);
  if (s.heatmap.found) {
    document.getElementById("hmStatus2").textContent = `HM: ${s.heatmap.filename}`;
    document.getElementById("hmMin2").textContent = s.heatmap.min.toFixed(4);
    document.getElementById("hmMax2").textContent = s.heatmap.max.toFixed(4);
  } else {
    document.getElementById("hmStatus2").textContent = `HM yok (${s.heatmap.filename})`;
    document.getElementById("hmMin2").textContent = "-";
    document.getElementById("hmMax2").textContent = "+";
  }
}

// =============================================================================
// 6. BAŞLATMA VE OLAY BAĞLANTILARI
// =============================================================================
async function initApp() {
  const res = await fetch("/api/init");
  const cfg = await res.json();
  state.maxRank = cfg.max_rank;
  state.maxCrowdn = cfg.max_crowdn;
  state.rankStats = cfg.rank_stats;

  const c = cfg.conf || {};
  document.getElementById("confBadges").innerHTML = `
    <span class="badge">run: <b>${cfg.trainid}/${cfg.analysisid}</b></span>
    <span class="badge">Toplam: <b>${cfg.total_rows}</b></span>
    <span class="badge">best<=<b>${c.bestranklowerlimit ?? "—"}</b></span>
    <span class="badge">worst>=<b>${c.worstrankupperlimit ?? "—"}</b></span>
    <span class="badge">patch: <b>${c.xynumofpatch ?? "—"}x${c.xynumofpatch ?? "—"}</b></span>
    <span class="badge">global emb: <b>${cfg.has_global_embeddings ? "OK" : "YOK"}</b></span>
  `;
  document.getElementById("rankConfNote").textContent =
    `conf sınırları -> best <= ${c.bestranklowerlimit ?? "—"} | worst >= ${c.worstrankupperlimit ?? "—"}`;

  const rMin = document.getElementById("rankMin");
  const rMax = document.getElementById("rankMax");
  const rTrack = document.getElementById("rankTrackActive");
  rMin.min = 1; rMin.max = cfg.max_rank; rMin.value = 1;
  rMax.min = 1; rMax.max = cfg.max_rank; rMax.value = cfg.max_rank;
  document.getElementById("rankRangeLabel").textContent = `1 — ${cfg.max_rank}`;
  updateDualTrack(rMin, rMax, rTrack);

  const onRankChange = (who) => {
    let v1 = parseInt(rMin.value, 10);
    let v2 = parseInt(rMax.value, 10);
    if (v1 > v2) {
      if (who === "min") { v1 = v2; rMin.value = v1; }
      else { v2 = v1; rMax.value = v2; }
    }
    document.getElementById("rankRangeLabel").textContent = `${v1} — ${v2}`;
    updateDualTrack(rMin, rMax, rTrack);
    drawRankHistogram();
    scheduleFilter(40);
  };
  rMin.addEventListener("input", () => onRankChange("min"));
  rMax.addEventListener("input", () => onRankChange("max"));
  document.getElementById("reverseRankHold").addEventListener("change", () => scheduleFilter(10));

  const crowdEl = document.getElementById("crowdnSlider");
  crowdEl.min = 0;
  crowdEl.max = cfg.max_crowdn;
  crowdEl.value = cfg.default_crowdn;
  crowdEl.addEventListener("input", () => {
    fetchCrowdnStatsAndFilter(parseInt(crowdEl.value, 10));
  });

  const mMin = document.getElementById("meanMin");
  const mMax = document.getElementById("meanMax");
  const mTrack = document.getElementById("meanTrackActive");
  const onMeanChange = (who) => {
    let v1 = parseFloat(mMin.value);
    let v2 = parseFloat(mMax.value);
    if (v1 > v2) {
      if (who === "min") { v1 = v2; mMin.value = v1; }
      else { v2 = v1; mMax.value = v2; }
    }
    document.getElementById("meanRangeLabel").textContent = `${v1.toFixed(4)} — ${v2.toFixed(4)}`;
    updateDualTrack(mMin, mMax, mTrack);
    drawMeanHistogram();
    scheduleFilter(50);
  };
  mMin.addEventListener("input", () => onMeanChange("min"));
  mMax.addEventListener("input", () => onMeanChange("max"));
  document.getElementById("reverseMeanHold").addEventListener("change", () => scheduleFilter(10));

  const alphaEl = document.getElementById("alphaSlider");
  alphaEl.addEventListener("input", () => {
    state.alpha = parseFloat(alphaEl.value);
    document.getElementById("alphaValLabel").textContent = state.alpha.toFixed(2);
    viewer1.setAlpha(state.alpha);
    viewer2.setAlpha(state.alpha);
  });

// Kritik Top-K slider (üst sınırı conf içindeki xynumofpatch * xynumofpatch değerinden alır)
  const topKEl = document.getElementById("topKSlider");
  const initTotalPatches = c.xynumofpatch ? c.xynumofpatch * c.xynumofpatch : 50;
  topKEl.min = 2;
  topKEl.max = Math.max(2, initTotalPatches);
  state.topK = Math.max(2, Math.min(state.topK, parseInt(topKEl.max, 10)));
  topKEl.value = String(state.topK);
  document.getElementById("topKValLabel").textContent = String(state.topK);

  topKEl.addEventListener("input", () => {
    state.topK = parseInt(topKEl.value, 10);
    document.getElementById("topKValLabel").textContent = String(state.topK);
    scheduleEmbeddingRefresh(60);
  });

  document.getElementById("showGlobalToggle").addEventListener("change", (e) => {
    state.showGlobal = e.target.checked;
    scatter1.resetView();
    scatter2.resetView();
  });

  document.querySelectorAll("thead th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.sort;
      if (state.sortKey === key) {
        state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
      } else {
        state.sortKey = key;
        state.sortDir = "asc";
      }
      updateSortHeaders();
      renderTable();
    });
  });

  drawRankHistogram();
  scatter1.draw();
  scatter2.draw();
  await fetchCrowdnStatsAndFilter(cfg.default_crowdn);
}

initApp();
// PCA 3D mode: the points in 3D, two chosen axes on the floor (principal components by default)
// and the scalar function f as the height. Drawn with Three.js.
//
// The floor axes come from main.js (``setPositions``: x, y in [-1, 1]; h, the value normalised to
// [0, 1]); the height is h times ``heightScale``. Seen this way the peaks of f stand up as
// mountains over the plane of the two components, so it shows whether the peaks the spine finds
// are separated along those components, or stacked on top of each other (then the components miss
// what sets them apart, and the peak profile or the Scatter mode will say which dimensions do).
//
// Colour as in the data view: peak region, field value, cluster or a chosen dimension; the peaks
// selected in the spine in full colour, the rest faded.
// Drag to orbit, shift-drag to pan, wheel to zoom, double-click to reset; click a point to
// report its index (the spine then selects its peak).

import * as THREE from 'three';
import { peakColor, regionColor } from './spineView.js';
import { clusterColor } from './dataView.js';

const FADE = 0.85;                 // how far unselected points fade towards the background
const HOME = { yaw: -2.2, pitch: 0.55, dist: 4.6 };

export class PcaView {
  /**
   * @param {HTMLElement} container
   * @param {{onPick?: (pointIndex: number|null) => void}} handlers
   */
  constructor(container, handlers = {}) {
    this.container = container;
    this.handlers = handlers;
    this.bg = [1, 1, 1];
    this.line = [0.6, 0.6, 0.6];
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(this.renderer.domElement);
    Object.assign(this.renderer.domElement.style, { display: 'block', touchAction: 'none', cursor: 'grab' });

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.05, 100);
    this.camera.up.set(0, 0, 1);
    Object.assign(this, HOME);
    this.target = new THREE.Vector3(0, 0, 0.5);

    this.doc = null;
    this.vis = null;
    this.n = 0;
    this.xy = null;                 // Float32Array, 2 per point, in [-1, 1]
    this.h = null;                  // Float32Array, the value in [0, 1]
    this.heightScale = 1;
    this.colorBy = 'region';
    this.custom = null;
    this.clusters = null;
    this.selectedPeaks = new Set();
    this.pointSize = 2.6;
    this.points = this.frame = null;

    this.labels = {};               // HTML labels of the axes, placed each frame
    for (const k of ['x', 'y', 'z', 'zLo', 'zHi']) {
      const d = document.createElement('div');
      d.className = 'pca-label' + (k.startsWith('z') && k !== 'z' ? ' tick' : '');
      container.appendChild(d);
      this.labels[k] = d;
    }
    this.dirty = true;
    this.#bindEvents();
    this.resize();
    this.#loop();
  }

  /** Load the points of ``doc``; ``xy`` flat [x0, y0, ...] in [-1, 1], ``h`` the value in [0, 1]. */
  setPoints(doc, xy, h) {
    this.doc = doc;
    this.vis = null;
    this.custom = this.clusters = null;
    if (this.colorBy === 'custom' || this.colorBy === 'cluster') this.colorBy = 'region';
    this.selectedPeaks = new Set();
    this.#dispose();
    const n = (this.n = doc.meta.num_points);
    this.xy = new Float32Array(2 * n);
    this.h = new Float32Array(n);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
    this.points = new THREE.Points(geo, new THREE.PointsMaterial({ size: this.pointSize, sizeAttenuation: false, vertexColors: true }));
    this.points.frustumCulled = false;
    this.scene.add(this.points);
    this.#buildFrame();
    this.setPositions(xy, h);
    this.reset();
  }

  /** Show nothing (a file this view cannot draw). */
  clear() {
    this.#dispose();
    this.doc = this.vis = null;
    this.n = 0;
    this.dirty = true;
  }

  /** Move the points: new floor positions and/or heights (pass null to keep one). */
  setPositions(xy, h) {
    if (!this.points) return;
    if (xy) { if (xy.length !== 2 * this.n) throw new Error('positions of the wrong length'); this.xy.set(xy); }
    if (h) { if (h.length !== this.n) throw new Error('heights of the wrong length'); this.h.set(h); }
    this.#updatePositions();
  }

  /** How tall the landscape stands (1: as tall as the floor is half wide). */
  setHeightScale(s) {
    this.heightScale = s;
    this.target.z = s / 2;
    this.#buildFrame();
    this.#updatePositions();
  }

  /** Names on the axes: {x, y, z} and the value range {zLo, zHi} (HTML-escaped already). */
  setAxisLabels(labels) {
    for (const [k, text] of Object.entries(labels)) if (this.labels[k]) this.labels[k].innerHTML = text;
    this.dirty = true;
  }

  setVisible(vis) {
    this.vis = vis;
    this.selectedPeaks = new Set([...this.selectedPeaks].filter((i) => i < vis.peaks.length));
    this.#updateColors();
  }

  setSelectedPeaks(indices) {
    this.selectedPeaks = new Set(indices);
    this.#updateColors();
  }

  /** Colour by 'region', 'value', 'custom' (see setCustomColors) or 'cluster'. */
  setColorBy(mode) {
    this.colorBy = ['value', 'custom', 'cluster'].includes(mode) ? mode : 'region';
    this.#updateColors();
  }

  setCustomColors(v) { this.custom = v; if (this.colorBy === 'custom') this.#updateColors(); }

  setClusters(labels) {
    this.clusters = labels && labels.length === this.n ? labels : null;
    if (this.colorBy === 'cluster') this.#updateColors();
  }

  refreshColors() { this.#updateColors(); }

  /** ``bg``: background, ``line``: the floor grid and axes ([r, g, b] sRGB in [0, 1]). */
  setTheme({ bg, line }) {
    this.bg = bg;
    if (line) this.line = line;
    this.renderer.setClearColor(new THREE.Color().setRGB(bg[0], bg[1], bg[2], THREE.SRGBColorSpace), 1);
    this.#buildFrame();
    this.#updateColors();
  }

  /** Back to the starting view. */
  reset() {
    Object.assign(this, HOME);
    this.target.set(0, 0, this.heightScale / 2);
    this.dirty = true;
  }

  resize() {
    const w = Math.max(this.container.clientWidth, 10), h = Math.max(this.container.clientHeight, 10);
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  /** Index of the point drawn nearest to client position (x, y) within ``radiusPx``, or -1. */
  pickPoint(clientX, clientY, radiusPx = 8) {
    if (!this.points) return -1;
    const el = this.renderer.domElement, rect = el.getBoundingClientRect();
    this.#placeCamera();
    const m = new THREE.Matrix4().multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse).elements;
    const px = clientX - rect.left, py = clientY - rect.top;
    const pos = this.points.geometry.attributes.position.array;
    let best = -1, bestD = radiusPx * radiusPx, bestDepth = Infinity;
    for (let i = 0; i < this.n; i++) {
      const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (w <= 0) continue;
      const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) / 2 * rect.width;
      const sy = (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) / 2 * rect.height;
      const d = (sx - px) ** 2 + (sy - py) ** 2;
      // within the radius, the point in front wins (it is the one drawn there)
      if (d <= radiusPx * radiusPx && (w < bestDepth - 0.02 || (Math.abs(w - bestDepth) <= 0.02 && d < bestD))) {
        best = i; bestD = d; bestDepth = w;
      }
    }
    return best;
  }

  dispose() {
    this.stopped = true;
    this.resizeObserver?.disconnect();
    this.#dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    for (const d of Object.values(this.labels)) d.remove();
  }

  // ---- internals --------------------------------------------------------
  #dispose() {
    if (this.points) {
      this.scene.remove(this.points); this.points.geometry.dispose(); this.points.material.dispose();
    }
    this.points = null;
  }

  /** The floor square with a grid, and the value axis standing at one corner. */
  #buildFrame() {
    if (this.frame) {
      this.scene.remove(this.frame);
      this.frame.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    }
    const H = this.heightScale, v = [];
    const seg = (a, b) => v.push(...a, ...b);
    for (let t = -1; t <= 1.0001; t += 0.5) { seg([t, -1, 0], [t, 1, 0]); seg([-1, t, 0], [1, t, 0]); }
    const grid = new THREE.BufferGeometry();
    grid.setAttribute('position', new THREE.Float32BufferAttribute(v, 3));
    const color = new THREE.Color().setRGB(this.line[0], this.line[1], this.line[2], THREE.SRGBColorSpace);
    const group = new THREE.Group();
    group.add(new THREE.LineSegments(grid, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.45 })));
    // the value axis, a unit post at the origin with ticks; #placeAxis moves it to the far corner
    const tick = 0.04, axis = [0, 0, 0, 0, 0, H];
    for (const f of [0, 0.25, 0.5, 0.75, 1]) axis.push(0, 0, f * H, tick, tick, f * H);
    const ag = new THREE.BufferGeometry();
    ag.setAttribute('position', new THREE.Float32BufferAttribute(axis, 3));
    this.zAxis = new THREE.LineSegments(ag, new THREE.LineBasicMaterial({ color }));
    group.add(this.zAxis);
    this.frame = group;
    this.scene.add(group);
    this.dirty = true;
  }

  #updatePositions() {
    if (!this.points) return;
    const pos = this.points.geometry.attributes.position.array;
    const H = this.heightScale;
    for (let i = 0; i < this.n; i++) {
      pos[3 * i] = this.xy[2 * i];
      pos[3 * i + 1] = this.xy[2 * i + 1];
      pos[3 * i + 2] = this.h[i] * H;
    }
    this.points.geometry.attributes.position.needsUpdate = true;
    this.dirty = true;
  }

  #updateColors() {
    if (!this.points || !this.doc) return;
    const doc = this.doc, col = this.points.geometry.attributes.color.array;
    const [lo, hi] = doc.meta.value_range ?? [0, 1];
    const span = hi - lo || 1;
    const lin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const bgLin = this.bg.map(lin);
    const owner = this.vis?.owner, region = doc.region, values = doc.data.values;
    const sel = this.vis && this.selectedPeaks.size ? this.selectedPeaks : null;
    const table = this.colorBy === 'region' && this.vis ? this.vis.peaks.map((id) => regionColor(id).map(lin)) : null;
    for (let i = 0; i < this.n; i++) {
      let rgb;
      if (table) rgb = table[owner[region[i]]];
      else if (this.colorBy === 'custom' && this.custom?.length === this.n) rgb = peakColor(this.custom[i]).map(lin);
      else if (this.colorBy === 'cluster' && this.clusters) rgb = clusterColor(this.clusters[i]).map(lin);
      else rgb = peakColor((values[i] - lo) / span).map(lin);
      const k = sel && !sel.has(owner[region[i]]) ? FADE : 0;
      col[3 * i] = rgb[0] * (1 - k) + bgLin[0] * k;
      col[3 * i + 1] = rgb[1] * (1 - k) + bgLin[1] * k;
      col[3 * i + 2] = rgb[2] * (1 - k) + bgLin[2] * k;
    }
    this.points.geometry.attributes.color.needsUpdate = true;
    this.dirty = true;
  }

  #placeCamera() {
    const c = this.camera, cp = Math.cos(this.pitch);
    c.position.set(this.target.x + this.dist * cp * Math.cos(this.yaw),
                   this.target.y + this.dist * cp * Math.sin(this.yaw),
                   this.target.z + this.dist * Math.sin(this.pitch));
    c.lookAt(this.target);
    c.updateMatrixWorld();
  }

  /**
   * The value axis stands at the floor corner farthest from the camera, so it never cuts across
   * the points; the names of X and Y sit on the floor edges nearest to it.
   */
  #placeAxis() {
    const c = this.camera.position;
    this.corner = [c.x > this.target.x ? -1 : 1, c.y > this.target.y ? -1 : 1];
    this.near = [-this.corner[0], -this.corner[1]];
    if (this.zAxis) {
      this.zAxis.position.set(this.corner[0], this.corner[1], 0);
      this.zAxis.scale.set(this.corner[0], this.corner[1], 1);      // ticks point out of the floor
    }
  }

  /** Put the HTML axis labels where their 3D anchors land on screen. */
  #placeLabels() {
    const el = this.renderer.domElement, w = el.clientWidth, h = el.clientHeight, H = this.heightScale;
    const [cx, cy] = this.corner, [nx, ny] = this.near;
    const at = { x: [0, 1.2 * ny, 0], y: [1.2 * nx, 0, 0], z: [cx, cy, H + 0.14],
                 zLo: [1.12 * cx, 1.12 * cy, 0], zHi: [1.12 * cx, 1.12 * cy, H] };
    const p = new THREE.Vector3();
    for (const [k, xyz] of Object.entries(at)) {
      const d = this.labels[k];
      p.set(...xyz).project(this.camera);
      const off = p.z > 1 || !this.points;
      d.style.display = off || !d.innerHTML ? 'none' : 'block';
      if (off) continue;
      d.style.left = `${((p.x + 1) / 2) * w}px`;
      d.style.top = `${((1 - p.y) / 2) * h}px`;
    }
  }

  #bindEvents() {
    const el = this.renderer.domElement;
    let drag = null;
    el.addEventListener('pointerdown', (ev) => {
      el.setPointerCapture?.(ev.pointerId);
      drag = { x: ev.clientX, y: ev.clientY, moved: false, yaw: this.yaw, pitch: this.pitch,
               target: this.target.clone(), pan: ev.shiftKey };
      el.style.cursor = 'grabbing';
    });
    el.addEventListener('pointermove', (ev) => {
      if (!drag) return;
      const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
      if (Math.hypot(dx, dy) > 4) drag.moved = true;
      if (!drag.moved) return;
      if (drag.pan) {
        // move the target along the screen; a pixel is this much at the target's distance
        const px = (2 * this.dist * Math.tan((this.camera.fov * Math.PI) / 360)) / Math.max(el.clientHeight, 1);
        const right = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0);
        const up = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 1);
        this.target.copy(drag.target).addScaledVector(right, -dx * px).addScaledVector(up, dy * px);
      } else {
        this.yaw = drag.yaw - dx * 0.008;
        this.pitch = Math.min(1.5, Math.max(-0.3, drag.pitch + dy * 0.008));
      }
      this.dirty = true;
    });
    el.addEventListener('pointerup', (ev) => {
      if (drag && !drag.moved) {
        const i = this.pickPoint(ev.clientX, ev.clientY);
        this.handlers.onPick?.(i < 0 ? null : i);
      }
      drag = null;
      el.style.cursor = 'grab';
    });
    el.addEventListener('dblclick', () => this.reset());
    el.addEventListener('wheel', (ev) => {
      ev.preventDefault();
      this.dist = Math.min(20, Math.max(0.4, this.dist * Math.exp(ev.deltaY * 0.0015)));
      this.dirty = true;
    }, { passive: false });
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(this.container);
  }

  #loop() {
    if (this.stopped) return;
    if (this.dirty) {
      this.#placeCamera();
      this.#placeAxis();
      this.renderer.render(this.scene, this.camera);
      this.#placeLabels();
      this.dirty = false;
    }
    requestAnimationFrame(() => this.#loop());
  }
}

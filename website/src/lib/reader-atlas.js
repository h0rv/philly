// Reader edition of the frozen W8 atlas. Keep original values for color bins,
// selection and overlays; round only when printing a measurement for readers.
import { grid, measured as originalMeasure, node, selector } from '../../../explorations/who-owns-philly/src/who_owns_philly/web/w8-dom.js';

const decimal = new Intl.NumberFormat('en-US', {minimumFractionDigits: 1, maximumFractionDigits: 1});
export function measured(value, unit) {
  if (Number.isFinite(value)) {
    if (unit === 'percent') return value === 100 ? '100%' : `${decimal.format(value)}%`;
    if (unit === 'percentage points') return `${decimal.format(value)} percentage points`;
  }
  return originalMeasure(value, unit);
}

const svgNode = tag => document.createElementNS('http://www.w3.org/2000/svg', tag);
const colors = ['#e2f0e7', '#b0d3bf', '#78b296', '#3c876c', '#155a46'];
const cache = new WeakMap();
const longitudeScale = Math.cos(40 * Math.PI / 180); // Local planar view at Philadelphia's latitude.
let serial = 0;

// Reject a whole feature if any ring is malformed; never close gaps or invent a boundary.
function project(area) {
  if (cache.has(area)) return cache.get(area);
  const g = area.geometry;
  const polygons = g?.type === 'Polygon' ? [g.coordinates] : g?.type === 'MultiPolygon' ? g.coordinates : null;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  const path = [];
  const ok = Array.isArray(polygons) && polygons.length && polygons.every(polygon =>
    Array.isArray(polygon) && polygon.length && polygon.every(ring => {
      if (!Array.isArray(ring) || ring.length < 4) return false;
      for (const [i, point] of ring.entries()) {
        if (!Array.isArray(point)) return false;
        const [lon, lat] = point;
        if (!Number.isFinite(lon) || !Number.isFinite(lat) || Math.abs(lon) > 180 || Math.abs(lat) > 90) return false;
        const x = lon * longitudeScale, y = -lat;
        x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
        path.push(`${i ? 'L' : 'M'}${x.toFixed(6)} ${y.toFixed(6)}`);
      }
      path.push('Z');
      return ring[0][0] === ring.at(-1)[0] && ring[0][1] === ring.at(-1)[1];
    }));
  const result = ok && x1 > x0 && y1 > y0 ? {d: path.join(''), x0, x1, y0, y1} : null;
  cache.set(area, result);
  return result;
}

function mapDrawing(title, rows, unit, choose, overlay, overlayRows) {
  const shapes = rows.filter(row => row.shape);
  const known = shapes.map(row => row.value).filter(Number.isFinite);
  const paths = new Map();
  if (!known.length) return {paths, figure: node('p', 'No mapped observations at this geography. See the area table for available values.')};
  const low = Math.min(...known), high = Math.max(...known);
  const svg = svgNode('svg');
  svg.setAttribute('role', 'group'); svg.setAttribute('aria-label', `${title} map`);
  const native = overlayRows.filter(r => r.shape && Number.isFinite(r.value));
  const extent = [...shapes, ...native];
  const x0 = Math.min(...extent.map(r => r.shape.x0)), x1 = Math.max(...extent.map(r => r.shape.x1));
  const y0 = Math.min(...extent.map(r => r.shape.y0)), y1 = Math.max(...extent.map(r => r.shape.y1));
  const pad = Math.max(y1 - y0, x1 - x0) / 35;
  svg.setAttribute('viewBox', `${x0-pad} ${y0-pad} ${x1-x0+2*pad} ${y1-y0+2*pad}`);
  // A pattern in screen-relative units distinguishes a null from the lowest bin.
  const hatch = svgNode('pattern'); hatch.id = `w8-null-${++serial}`;
  const pitch = Math.max(x1-x0, y1-y0)/70;
  for (const attr of ['width','height']) hatch.setAttribute(attr, String(pitch));
  hatch.setAttribute('patternUnits', 'userSpaceOnUse');
  const base = svgNode('rect'); base.setAttribute('width', pitch); base.setAttribute('height', pitch); base.setAttribute('fill', '#eeeeea');
  const stripe = svgNode('path'); stripe.setAttribute('d', `M0 ${pitch}L${pitch} 0`); stripe.setAttribute('stroke', '#6d706f'); stripe.setAttribute('stroke-width', pitch/4);
  hatch.append(base, stripe); const defs = svgNode('defs'); defs.append(hatch); svg.append(defs);
  for (const [i, row] of shapes.entries()) {
    const path = svgNode('path'); paths.set(row.area.id, path);
    const label = `${row.area.label}: ${measured(row.value, unit)}`;
    path.setAttribute('d', row.shape.d); path.setAttribute('fill-rule', 'evenodd');
    const bin = low === high ? 0 : Math.min(4, Math.floor(5 * (row.value - low) / (high-low)));
    path.setAttribute('fill', Number.isFinite(row.value) ? colors[bin] : `url(#${hatch.id})`);
    path.setAttribute('aria-label', label); path.setAttribute('role', 'button'); path.setAttribute('tabindex', i ? '-1' : '0');
    const tip = svgNode('title'); tip.textContent = label; path.append(tip);
    path.addEventListener('click', () => choose(row.area.id));
    path.addEventListener('keydown', event => {
      const offsets = {ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1};
      if (['Enter',' '].includes(event.key)) { event.preventDefault(); choose(row.area.id); return; }
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? shapes.length-1 :
        event.key in offsets ? (i+offsets[event.key]+shapes.length) % shapes.length : null;
      if (next === null) return;
      event.preventDefault(); choose(shapes[next].area.id); paths.get(shapes[next].area.id).focus();
    });
    svg.append(path);
  }
  const ramp = node('span'); ramp.className = 'w8-ramp'; ramp.setAttribute('aria-hidden', 'true');
  for (const color of low === high ? colors.slice(0,1) : colors) { const swatch = node('i'); swatch.style.background = color; ramp.append(swatch); }
  const legend = low === high ? `All measured areas: ${measured(low, unit)}.` :
    `Light to dark: ${measured(low, unit)} to ${measured(high, unit)}, in five equal intervals.`;
  const caption = node('figcaption', ramp, legend, ' Hatching means unavailable. Use the area list or the arrow keys to inspect a boundary.');
  if (overlay) {
    if (native.length) {
      const values = native.map(r => r.value), min = Math.min(...values), max = Math.max(...values);
      const strokes = ['#d1a6cf', '#bc78b2', '#a74f92', '#802768', '#551046'];
      const group = svgNode('g'); group.dataset.overlay = overlay.geography;
      group.setAttribute('aria-hidden', 'true'); group.setAttribute('pointer-events', 'none');
      for (const row of native) {
        const bin = min === max ? 0 : Math.min(4, Math.floor(5 * (row.value-min)/(max-min)));
        const edge = svgNode('path'); edge.setAttribute('d', row.shape.d); edge.setAttribute('fill', 'none');
        edge.setAttribute('stroke', strokes[bin]); edge.setAttribute('stroke-width', String(1.2 + bin * .38));
        edge.setAttribute('vector-effect','non-scaling-stroke'); group.append(edge);
      }
      svg.append(group);
      const samples = node('span'); samples.className = 'w8-ramp'; samples.setAttribute('aria-hidden','true');
      for (const color of min === max ? strokes.slice(0,1) : strokes) { const swatch = node('i'); swatch.style.background = color; samples.append(swatch); }
      caption.append(node('div', samples, `${overlay.label} (${overlay.geography} outlines): ${measured(min,overlay.unit)} to ${measured(max,overlay.unit)}. Darker, thicker lines mean higher values. No outline for missing values or boundaries. See the overlay table for exact observations.`));
    } else caption.append(node('p', `No observed ${overlay.geography} boundaries for this overlay. It is not mapped.`));
  }
  return {paths, figure: node('figure', svg, caption)};
}

// Join only on a public feature ID at the native geography, never a nearby polygon or a name.
export function atlas({title, geography, areas, values, unit, columns, cells, detail, selected, onSelect, overlay}) {
  const matching = areas.filter(area => area.geography === geography).sort((a,b) => a.label.localeCompare(b.label));
  const rows = matching.map(area => ({area, value: values.get(area.id), shape: project(area)}));
  const byId = new Map(rows.map(row => [row.area.id, row]));
  const info = node('div'); info.className = 'w8-detail'; info.setAttribute('aria-live','polite');
  const {field, select} = selector(`${geography} to inspect`, matching, choose);
  const overlayRows = overlay ? areas.filter(a => a.geography === overlay.geography).map(area => ({area, value:overlay.values.get(area.id), shape:project(area)})) : [];
  const {paths, figure} = mapDrawing(title, rows, unit, choose, overlay, overlayRows);
  const selectRow = node('div', field, info); selectRow.className = 'w8-inspect';
  const layout = node('div', figure, selectRow); layout.className = 'w8-mapgrid';
  function choose(id) {
    const row = byId.get(id); if (!row) return;
    select.value = id; onSelect?.(id);
    const focusId = paths.has(id) ? id : paths.keys().next().value;
    for (const [key, path] of paths) {
      path.setAttribute('aria-pressed', String(key === id)); path.setAttribute('tabindex', key === focusId ? '0' : '-1');
    }
    info.replaceChildren(node('h4', row.area.label), node('p', `${title}: ${measured(row.value, unit)}`));
    if (!row.shape) info.append(node('p', 'Boundary unavailable. This area is not mapped.'));
    if (detail) info.append(detail(row.area));
  }
  if (rows.length) choose(byId.has(selected) ? selected : rows[0].area.id);
  else { select.disabled = true; info.textContent = `No ${geography} areas in this release.`; }
  const table = grid(title, [geography, ...columns, 'Boundary'], rows.map(({area, shape}) =>
    [area.label, ...cells(area), shape ? 'Published' : 'Unavailable']));
  const list = node('details', node('summary', `Area table (${rows.length})`), table);
  const result = node('div', node('h3', title), node('p', `Published geography: ${geography}.`), layout, list);
  if (overlay) result.append(node('p', `Overlay: ${overlay.label}. Outlines refer only to ${overlay.geography} observations, not to the areas they cross. Boundaries without a verified observation are not drawn.`),
    node('p', overlay.note), node('p', `Overlay source: ${overlay.source}`),
    node('details', node('summary', `Overlay table (${overlay.geography})`), grid(overlay.label, [overlay.geography, 'Observed value', 'Boundary'], overlayRows.map(r => [r.area.label, measured(r.value,overlay.unit), r.shape ? 'Published' : 'Unavailable']))));
  return result;
}

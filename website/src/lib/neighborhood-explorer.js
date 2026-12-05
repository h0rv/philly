import { node, selector, source } from '../../../explorations/who-owns-philly/src/who_owns_philly/web/w8-dom.js';
import { atlas, measured } from './reader-atlas.js';

const neighborhood = 'Neighborhood';
const tract = '2020 Census tract';
const rentalLayer = 'licensed-outside-philadelphia';
const topics = [
  { id: 'rentals', label: 'Rental properties with mail outside the city' },
  { id: 'mail', label: 'Mail destinations by neighborhood' },
  { id: 'pressure', label: 'Housing pressure by neighborhood' },
  { id: 'filings', label: 'Eviction filings by census tract' },
];
const mailMeasures = [
  { id: 'parcelSharePct', label: 'Share of all private accounts', unit: 'percent' },
  { id: 'dollarSharePct', label: 'Share of known 2027 assessed dollars', unit: 'percent' },
  { id: 'parcels', label: 'Number of private accounts', unit: 'count' },
  { id: 'dollars', label: 'Known 2027 assessed dollars', unit: 'USD' },
];

function controls(...fields) {
  const row = node('div', ...fields);
  row.className = 'w8-controls';
  return row;
}

// Keep the filters mounted as the map changes so selection never steals focus.
// The atlas still owns the boundary buttons, live area readout and data tables.
function mapPanel(...fields) {
  const plot = node('div');
  const inspector = node('div');
  const notes = node('div');
  const sidebar = node('div', ...(fields.length ? [controls(...fields)] : []), inspector, notes);
  sidebar.className = 'atlas-sidebar';
  const panel = node('div', plot, sidebar);
  panel.className = 'atlas-panel';
  function update(map, ...context) {
    inspector.replaceChildren(map.querySelector('.w8-inspect'));
    plot.replaceChildren(map);
    notes.replaceChildren(...context);
  }
  return { panel, update };
}

function mailView(mail, drawMap) {
  // The receipt publishes individual foreign countries citywide, not by neighborhood.
  const tiers = mail.tiers.filter(t => !t.id.startsWith('country:'));
  const tier = selector('Mail destination', tiers, draw);
  const measure = selector('Mail measure', mailMeasures, draw);
  const view = mapPanel(tier.field, measure.field);
  function draw() {
    const t = tiers.find(t => t.id === tier.select.value);
    const m = mailMeasures.find(m => m.id === measure.select.value);
    const values = new Map(mail.neighborhoods.map(r => [r.areaId, r.tiers[t.id]?.[m.id]]));
    view.update(drawMap({
      title: `${t.label}: ${m.label}`, geography: neighborhood, values, unit: m.unit,
      credit: 'Philadelphia Office of Property Assessment. Property locations and tax mailing addresses.',
    }), node('p', t.id === 'city' ? 'Includes all Philadelphia mailing addresses. It does not tell us whether an owner lives there.'
      : t.id === 'outside-domestic' ? 'Includes mail elsewhere in the United States, outside Pennsylvania. It excludes foreign addresses.' : t.note));
  }
  draw();
  return node('div', view.panel,
    node('details', node('summary', 'Mail sources and coverage'), node('p', mail.note), source('Philadelphia Office of Property Assessment, assessment roll and mailing records.')));
}

function pressureView(layers, geography, drawMap) {
  const atLevel = layers.filter(l => l.geography === geography);
  const measure = selector(geography === tract ? 'Filing measure' : 'Neighborhood measure', atLevel, draw);
  const filingLayers = layers.filter(l => l.geography === tract);
  const outline = geography === neighborhood ? selector('Census tract outlines', [
    { id: '', label: 'No outlines' }, ...filingLayers,
  ], draw) : null;
  if (geography === neighborhood) measure.select.value = 'growth';
  const view = mapPanel(measure.field, ...(outline ? [outline.field] : []));
  function draw() {
    const layer = atLevel.find(l => l.id === measure.select.value);
    // Pass the second layer to the atlas as a separate geography, never as neighborhood values.
    const overlay = filingLayers.find(l => l.id === outline?.select.value);
    view.update(drawMap({
      title: layer.label, geography, values: layer.values, unit: layer.unit, overlay, credit: layer.source,
    }), node('p', layer.note), node('details', node('summary', 'Source for this measure'), source(layer.source)));
  }
  draw();
  return view.panel;
}

function render(root, { schemaVersion, asOf, areas, mail, squeeze }) {
  if (schemaVersion !== 1) throw Error('Unsupported map receipt');
  const selected = new Map();
  const layers = squeeze.layers.map(layer => {
    // Public downloads retain the field codes. On the map, name the publisher
    // and explain the measurement rather than showing an internal table name.
    let credit = 'Philadelphia Office of Property Assessment, property and assessment records.';
    let note = layer.note;
    if (layer.geography === tract) {
      credit = 'Eviction Tracking System, Philadelphia Legal Assistance and City census tract boundaries. Full credits appear below the map.';
      if (layer.id === 'filing-rate') {
        note = 'We divided placed filings by the Census Bureau’s 2016 to 2020 estimate of renter households. Its margin of error is at 90% confidence. This rate is our calculation, not the publisher’s monthly rate. We leave a rate blank where the estimate cannot support it.';
      }
    } else if (['income', 'renters', 'acs-margin'].includes(layer.id)) {
      credit = 'US Census Bureau, 2020 to 2024 American Community Survey. We allocated tract estimates to neighborhoods using housing unit counts from the 2020 census blocks.';
    } else if (layer.id.startsWith('licensed-') || layer.id.startsWith('all-outside-')) {
      credit = 'Philadelphia Office of Property Assessment and Department of Licenses and Inspections.';
    }
    if (layer.id === rentalLayer) note = 'We counted every private property account in the neighborhood with an active residential rental license, even if we could not place its mailing address.';
    return { ...layer, label: layer.id === rentalLayer ? 'Share of licensed rental accounts with mail outside Philadelphia' : layer.label, note, source: credit, values: new Map(layer.observations.map(o => [o.areaId, o.value])) };
  });
  function drawMap({ title, geography, values, unit, overlay, credit }) {
    const display = atlas({ title, geography, areas, values, unit, overlay,
      columns: [title], cells: area => [measured(values.get(area.id), unit)],
      selected: selected.get(geography), onSelect: id => selected.set(geography, id),
    });
    display.querySelector('figcaption')?.append(node('p', `Source: ${credit} Records assembled ${asOf}.`));
    return display;
  }
  function show(id) {
    let content;
    if (id === 'rentals') {
      const layer = layers.find(layer => layer.id === rentalLayer);
      const view = mapPanel();
      view.update(drawMap({ ...layer, title: layer.label, credit: layer.source }), node('p', layer.note));
      content = view.panel;
    } else if (id === 'mail') content = mailView(mail, drawMap);
    else content = pressureView(layers, id === 'filings' ? tract : neighborhood, drawMap);
    root.querySelector('[data-map-view]').replaceChildren(content);
    for (const intro of root.querySelectorAll('[data-topic]')) intro.hidden = intro.dataset.topic !== id;
  }
  const picker = selector('Map topic', topics, show);
  const requested = new URLSearchParams(location.search).get('map');
  picker.select.value = topics.some(topic => topic.id === requested) ? requested : 'rentals';
  show(picker.select.value);
  root.querySelector('[data-map-picker]').replaceChildren(picker.field);
}

export function prepareExplorer(root) {
  const status = root.querySelector('[data-map-status]');
  let loading = false;
  async function open() {
    if (!root.open || loading) return;
    loading = true;
    status.textContent = 'Loading the map data…';
    try {
      const link = root.querySelector('[data-map-receipt]');
      const response = await fetch(link.href, { mode: 'same-origin', redirect: 'error' });
      if (!response.ok) throw Error('Map receipt unavailable');
      render(root, await response.json());
      status.textContent = '';
      root.removeEventListener('toggle', open);
    } catch {
      status.textContent = 'The map data could not be loaded. Close and reopen the maps to try again, or use the public data link below.';
    } finally {
      loading = false;
    }
  }
  root.addEventListener('toggle', open);
  if (location.hash === '#neighborhood-maps') root.open = true;
  open(); // A restored page or a reader may already have opened the disclosure.
}

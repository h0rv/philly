import { facts, grid, measured, node, selector, source } from './w8-dom.js';
import { atlas } from './w8-map.js';

const views = [
  ['concentration', 'The 80/20 question', concentration],
  ['mail', 'Where money mails', mail],
  ['squeeze', 'The squeeze map', squeeze],
  ['wall', 'Compliance and transparency', wall],
];
const currencyShort = new Intl.NumberFormat('en-US', {style: 'currency', currency: 'USD', notation: 'compact', maximumFractionDigits: 2});
const pct = value => Number.isFinite(value) ? `${value.toLocaleString('en-US', {maximumFractionDigits: 2})}%` : 'Unavailable';
function index(rows, key = 'id') {
  const result = new Map(rows.map(row => [row[key], row]));
  if (result.size !== rows.length || [...result.keys()].some(id => typeof id !== 'string' || !id.length)) throw Error('Invalid feature or record ID');
  return result;
}
function check(data) {
  if (data.schemaVersion !== 1 || !data.asOf || !data.concentration.address || !data.concentration.value) throw Error('Unexpected release');
  const areas = index(data.areas);
  const inGeography = (id, level) => { if (areas.get(id)?.geography !== level) throw Error('Feature geography mismatch'); };
  const sectors = index(data.concentration.sectors);
  if (!['all', 'housing', 'commercial-industrial'].every(key => sectors.has(key))) throw Error('Missing sector');
  index(data.mail.tiers); index(data.mail.neighborhoods, 'areaId');
  data.mail.neighborhoods.forEach(row => inGeography(row.areaId, 'Neighborhood'));
  index(data.squeeze.layers);
  for (const layer of data.squeeze.layers) {
    index(layer.observations, 'areaId'); layer.observations.forEach(row => inGeography(row.areaId, layer.geography));
  }
  index(data.squeeze.ranking, 'areaId'); data.squeeze.ranking.forEach(row => inGeography(row.areaId, 'Neighborhood'));
  index(data.wall.rows);
}

function bar(value) {
  if (!Number.isFinite(value)) return node('span', 'Unavailable');
  const meter = node('meter'); meter.min = 0; meter.max = 100; meter.value = value;
  meter.setAttribute('aria-hidden', 'true');
  return meter;
}
function concentration(panel, {concentration: {address, value, sectors}}) {
  panel.append(node('p', 'Two ways to rank private owners answer two different questions. The largest fifth by number of addresses is not the same ranking as the largest fifth by assessed value.'));
  const cards = node('div'); cards.className = 'w8-pair';
  for (const [row, label, desc, unit] of [[address, 'Rank by address count', 'of owner/address pairs', 'count'], [value, 'Rank by assessed value', 'of assessed dollars', 'USD']]) {
    const main = node('strong', pct(row.sharePct)); main.className = 'w8-big';
    const card = node('div', node('h3', label), main, node('p', desc), bar(row.sharePct),
      facts([['In the top fifth', measured(row.amount, unit)], ['Full denominator', measured(row.total, unit)]]));
    if (unit === 'USD' && Number.isFinite(row.amount)) card.append(node('p', `${currencyShort.format(row.amount)} in the value-ranked fifth.`));
    card.append(node('p', row.note), source(row.source)); cards.append(card);
  }
  const result = node('div'); result.className = 'w8-detail'; result.setAttribute('aria-live', 'polite');
  function show(id) {
    const r = sectors.find(row => row.id === id);
    result.replaceChildren(node('h4', r.label), facts([
      ['Top fifth share of sector value', pct(r.sharePct)], ['Top fifth assessed dollars', measured(r.amount, 'USD')],
      ['All assessed dollars in sector', measured(r.total, 'USD')], ['Groups in top fifth', measured(r.topGroups)], ['All eligible groups', measured(r.groups)],
    ]), bar(r.sharePct), node('p', r.note), source(r.source));
  }
  const {field, select} = selector('Sector or exclusion', sectors, show);
  select.value = 'all'; show('all');
  panel.append(cards, node('h3', 'Is it just skyscrapers?'), node('p', 'Compare housing with commercial and industrial property. Within each sector, owners are ranked again by the value of their holdings in that sector. The same owners need not make each cutoff.'), field, result);
}

function mail(panel, {areas, mail: data}) {
  panel.append(node('p', 'A mailing destination is not proof of residence, occupancy or ownership. A Philadelphia occupancy proxy is a record match, not an observation of who lives there. Foreign destinations and missing destinations are separate.'), node('p', data.note), source(data.source));
  if (!data.tiers.length) { panel.append(node('p', 'No mailing tiers available.')); return; }
  if (data.occupancy?.length) panel.append(node('div', node('h3','Philadelphia mail: what the dwelling licenses say'),
    node('p','OPA has no citywide owner-occupancy field. These are statements on checked active L&I licenses for Philadelphia-mail accounts, not verified occupants. A missing license is not a No.'),
    grid('Philadelphia-mail accounts by license statement', ['Owner-occupied response on checked licenses','Accounts','Known 2027 assessments'],
      data.occupancy.map(r=>[r.statement,measured(r.accounts),measured(r.knownDollars,'USD')]))));
  const byArea = index(data.neighborhoods, 'areaId');
  const tier = selector('Mail destination tier', data.tiers, draw);
  const measure = selector('Measure', [{id: 'parcels', label: 'Parcels'}, {id: 'dollars', label: 'Assessed dollars'}], draw);
  const scale = selector('Map shading', [{id: 'share', label: 'Share within each area'}, {id: 'total', label: 'Total in tier'}], draw);
  const controls = node('div', tier.field, measure.field, scale.field); controls.className = 'w8-controls';
  const results = node('div'); panel.append(controls, results);
  let selected;
  function draw() {
    const t = data.tiers.find(t => t.id === tier.select.value);
    const key = measure.select.value, money = key === 'dollars';
    const unit = money ? 'USD' : 'count', label = money ? 'Assessed dollars' : 'Parcels';
    const share = money ? 'dollarSharePct' : 'parcelSharePct';
    const shareLabel = money ? 'Share of all supported assessed dollars' : 'Share of all parcels';
    const byShare = scale.select.value === 'share', mapKey = byShare ? share : key;
    const cells = cell => [measured(cell?.[key], unit), measured(cell?.[share], 'percent')];
    const city = grid('Citywide mail destinations', ['Tier', label, shareLabel], data.tiers.map(t => [t.label, ...cells(data.city[t.id])]));
    const title = `${t.label}: ${byShare ? shareLabel : label}`;
    const values = new Map(data.neighborhoods.map(r => [r.areaId, r.tiers[t.id]?.[mapKey]]));
    const map = atlas({title, geography: 'Neighborhood', areas, values, unit: byShare ? 'percent' : unit,
      columns: [label, shareLabel], cells: a => cells(byArea.get(a.id)?.tiers[t.id]), selected, onSelect: id => { selected = id; },
      detail: a => facts([[label, cells(byArea.get(a.id)?.tiers[t.id])[0]], [shareLabel, cells(byArea.get(a.id)?.tiers[t.id])[1]]])});
    results.replaceChildren(node('p', t.note), city, map);
  }
  draw();
}

function squeeze(panel, {squeeze: data, areas}) {
  panel.append(node('p', 'Compare observed outside-city mail with assessments and housing pressure. Mail is not birthplace. Court filings are not completed evictions. Each measure stays at the geography where it was published.'));
  const areaById = index(areas), layers = index(data.layers), maps = new Map();
  for (const l of data.layers) maps.set(l.id, new Map(l.observations.map(o => [o.areaId, o.value])));
  const byGeo = new Map();
  const layer = selector('Housing pressure measure', data.layers, draw);
  const overlaySelector = selector('Contextual overlay', [{id:'',label:'No overlay'}, ...data.layers], draw);
  const controls = node('div', layer.field, overlaySelector.field); controls.className = 'w8-controls';
  const host = node('div'); panel.append(controls, host);
  function draw() {
    const l = layers.get(layer.select.value);
    if (!l) { host.replaceChildren(node('p', 'No published measures available.')); return; }
    for (const opt of overlaySelector.select.options) opt.disabled = opt.value === l.id;
    if (overlaySelector.select.value === l.id) overlaySelector.select.value = '';
    const secondary = layers.get(overlaySelector.select.value);
    const overlay = secondary && {...secondary, values: maps.get(secondary.id)};
    const vals = maps.get(l.id);
    const detail = area => facts(data.layers.map(other => [other.label, other.geography === area.geography ?
      measured(maps.get(other.id).get(area.id), other.unit) : `Unavailable here (${other.geography} measure)`]));
    host.replaceChildren(node('p', l.note), source(l.source), atlas({title: l.label, geography: l.geography, areas,
      values: vals, unit: l.unit, selected: byGeo.get(l.geography), onSelect: id => byGeo.set(l.geography, id),
      columns: [l.label], cells: area => [measured(vals.get(area.id), l.unit)], detail, overlay}));
  }
  draw();
  const neighborhoodLayer = data.layers.find(l => l.geography === 'Neighborhood');
  const ranking = data.ranking.filter(r => Number.isInteger(r.rank) && r.rank >= 1 && r.rank <= 15).sort((a,b) => a.rank-b.rank);
  panel.append(node('h3', 'Published neighborhood ranking'), node('p', data.rankingNote), source(data.rankingSource));
  if (!ranking.length) { panel.append(node('p', 'A top 15 ranking is unavailable.')); return; }
  const rows = ranking.map(({rank, areaId}) => {
    const label = areaById.get(areaId).label;
    if (!neighborhoodLayer) return [String(rank), label];
    const jump = node('button', label); jump.type = 'button';
    jump.addEventListener('click', () => {
      if (layers.get(layer.select.value)?.geography !== 'Neighborhood') layer.select.value = neighborhoodLayer.id;
      byGeo.set('Neighborhood', areaId); draw(); host.querySelector('select')?.focus();
    });
    return [String(rank), jump];
  });
  panel.append(grid('Ranks 1 through 15, as published', ['Rank','Neighborhood'], rows));
}

function wall(panel, {wall: {rows, cases}}) {
  panel.append(node('p', 'An issue date does not establish when an owner received notice. An open record is not proof of a missed legal deadline. A corporate filing may name a person in a role without saying who owns equity.'),
    node('p', 'Unknown means the count or the eligible population was not established. It is not zero. A checked sample cannot establish how many owners citywide are legally hidden.'));
  if (!rows.length) { panel.append(node('p', 'No verified compliance or transparency records available.')); return; }
  const display = n => Number.isFinite(n) ? measured(n) : 'Unknown (not established)';
  const detail = node('div'); detail.className = 'w8-detail'; detail.setAttribute('aria-live', 'polite');
  function draw(id) {
    const r = rows.find(r => r.id === id);
    detail.replaceChildren(node('h3', r.label), facts([['Observed count', display(r.count)], ['Eligible denominator', display(r.eligible)],
      ['Unit', r.unit], ['Who or what is eligible?', r.population]]), node('p', r.note), source(r.source));
  }
  const {field} = selector('Record check', rows, draw);
  panel.append(field, detail, grid('All record checks', ['Question or record', 'Observed count', 'Eligible denominator', 'Unit'],
    rows.map(r => [r.label, display(r.count), display(r.eligible), r.unit])));
  draw(rows[0].id);
  if (cases?.length) panel.append(node('details', node('summary', `Public records for ${cases.length} outside-PA mail titles`),
    node('p', 'These titles were chosen by number of deed-verified sites with outside-PA mail, not by allegations or eviction filings. The PA filing is a registration name match, not an equity identifier. A role is not a beneficial share.'),
    grid('Organizational mail cohort, not an eviction ranking', ['Recorded company title', 'Verified sites', 'Example deed and recording date', 'PA filing name match', 'Reported state roles', 'Ultimate human ownership test'],
      cases.map(r => [r.title, measured(r.sites), `${r.deed} (${r.recorded})`, r.registration, r.roles, r.status]))));
}

export async function mount(root) {
  try {
    const url = new URL(root.dataset.src, document.baseURI);
    if (url.origin !== location.origin) throw Error('Unexpected receipt location');
    const response = await fetch(url, {redirect: 'error'});
    if (!response.ok) throw Error('No public receipt');
    const data = await response.json(); check(data);
    const report = root.dataset.layout === 'report';
    const navigation = node(report ? 'nav' : 'div'); navigation.className = 'w8-tabs';
    if (!report) navigation.setAttribute('role','tablist');
    navigation.setAttribute('aria-label','Wave 8 views');
    const status = node('p', `Evidence edition: ${data.asOf}. `);
    const receipt = node('a','Read the public data (JSON)'); receipt.href = url; status.append(receipt);
    const panels = views.map(([key, label]) => {
      const heading = node('h2', label); heading.id = `w8-heading-${key}`;
      const panel = node('section', heading); panel.id = `w8-panel-${key}`; panel.hidden = !report; panel.tabIndex = report ? -1 : 0;
      if (!report) panel.setAttribute('role','tabpanel');
      panel.setAttribute('aria-labelledby', report ? heading.id : `w8-tab-${key}`);
      if (typeof data[key].finding === 'string' && data[key].finding.trim()) {
        const finding = node('p', data[key].finding); finding.className = 'w8-finding'; panel.append(finding);
      }
      return panel;
    });
    if (report) {
      views.forEach(([, label, render], i) => {
        const a = node('a', `${i+1}. ${label}`); a.href = `#${panels[i].id}`; navigation.append(a);
        render(panels[i], data);
      });
      root.replaceChildren(status, navigation, ...panels);
      // Deep links may arrive before the receipt. Honor the original fragment.
      panels.find(p => `#${p.id}` === location.hash)?.scrollIntoView();
      return;
    }
    const rendered = new Set();
    function open(i) {
      if (!rendered.has(i)) { views[i][2](panels[i], data); rendered.add(i); }
      tabs.forEach((tab, j) => { tab.setAttribute('aria-selected',String(i === j)); tab.tabIndex = i === j ? 0 : -1; panels[j].hidden = i !== j; });
    }
    const tabs = views.map(([key, label], i) => {
      const tab = node('button', label); tab.type = 'button'; tab.id = `w8-tab-${key}`;
      tab.setAttribute('role','tab'); tab.setAttribute('aria-controls', panels[i].id);
      tab.onclick = () => open(i);
      tab.onkeydown = e => {
        const next = {Home:0, End:3, ArrowLeft:(i+3)%4, ArrowRight:(i+1)%4}[e.key];
        if (next === undefined) return; e.preventDefault(); tabs[next].focus(); open(next);
      };
      return tab;
    });
    navigation.append(...tabs); root.replaceChildren(status, navigation, ...panels); open(0);
  } catch {
    if (root.dataset.layout === 'report' && root.querySelector('section')) {
      root.prepend(node('p', 'The interactive controls could not load. The report text below is from the public release.'));
    } else {
      root.replaceChildren(node('p', 'The verified Wave 8 public evidence is unavailable or could not be read. No results are shown.'));
    }
  }
}

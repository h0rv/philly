// All evidence strings, including labels and citations, become text, never markup.
export function node(tag, ...children) {
  const element = document.createElement(tag);
  element.append(...children);
  return element;
}

const count = new Intl.NumberFormat('en-US', {maximumFractionDigits: 4});
const dollars = new Intl.NumberFormat('en-US', {
  style: 'currency', currency: 'USD', minimumFractionDigits: 0, maximumFractionDigits: 2,
});
export function measured(value, unit = 'count') {
  if (!Number.isFinite(value)) return 'Unavailable';
  if (unit === 'USD') return dollars.format(value);
  if (unit === 'percent') return `${count.format(value)}%`;
  return unit === 'count' ? count.format(value) : `${count.format(value)} ${unit}`;
}
let fieldId = 0;
export function selector(label, items, onChange) {
  const select = node('select'); select.id = `w8-select-${++fieldId}`;
  const name = node('label', label); name.htmlFor = select.id;
  for (const item of items) select.add(new Option(item.label, item.id));
  select.addEventListener('change', () => onChange(select.value));
  const field = node('div', name, select); field.className = 'w8-field';
  return {select, field};
}
export function grid(caption, headers, rows) {
  const table = node('table', node('caption', caption));
  const head = table.createTHead().insertRow();
  for (const label of headers) {
    const th = node('th', label); th.scope = 'col'; head.append(th);
  }
  const body = table.createTBody();
  for (const cells of rows) {
    const tr = body.insertRow();
    const th = node('th', cells[0]); th.scope = 'row'; tr.append(th);
    for (const value of cells.slice(1)) tr.insertCell().append(value);
  }
  const wrap = node('div', table);
  wrap.className = 'w8-table';
  return wrap;
}
export function facts(pairs) {
  const dl = node('dl');
  for (const [term, value] of pairs) dl.append(node('div', node('dt', term), node('dd', value)));
  return dl;
}
export function source(text) {
  const p = node('p', `Source: ${text || 'not supplied'}`);
  p.className = 'w8-source';
  return p;
}

// Start the built site(s) separately. From the repository root, for example:
// node explorations/who-owns-philly/tests/check_reader_site.cjs http://127.0.0.1:4321/ http://127.0.0.1:4322/philly/
// Each argument is a site base, not an exploration URL. One base is enough.
// Uses an installed Playwright (1.49+) and Chromium; no build, installs or data pulls.
// PLAYWRIGHT_MODULE and CHROMIUM_EXECUTABLE (or CHROME_PATH) override their locations.
'use strict';
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const section = 'explorations/who-owns-philly/';
const chapters = ['ownership', 'buyers', 'residents', 'transparency'];
const headline = 'Who owns Philly?';
const chapterHeadings = ['The short answer', 'Are foreign buyers or Wall Street taking over?',
  'Where did residents keep reporting problems?', 'Can you find the person behind the LLC?'];
const topics = [
  ['ownership', 'Ownership'], ['buyers', 'Buyers and lenders'], ['neighborhood-maps', 'Maps'],
  ['residents', 'What tenants face'], ['transparency', 'Company records'], ['methodology', 'Sources'],
];
const methodIds = ['holdings', 'conditions', 'purchases', 'resale-methods', 'company-records', 'reproduce'];
const evidence = path.join(__dirname, '../evidence');
const figures = ['money-tracts.svg', 'money-platforms.svg'];
const expectedFiles = [
  'evidence/w8-site.json', ...figures.map(f => `methodology/figures/${f}`),
  ...['motion-purchases-annual.csv', 'motion-comparison.json', 'motion-lenders.json', 'motion-origins.csv',
    'motion-origins-platform-tracts.csv', 'motion-tracts.csv', 'motion-flips.json'].map(f => `money-in-motion/tables/${f}`),
  'money-in-motion/MONEY_IN_MOTION_REPLAY.md',
  ...['purchases', 'lenders', 'origins', 'tracts', 'flips', 'comparison'].map(s => `money-in-motion/sources/MOTION_${s.toUpperCase()}.md`),
  'money-in-motion/RECORD_CHECKS_REPLAY.md', ...['mortgages', 'resales'].flatMap(s =>
    [`money-in-motion/records/review-${s}.json`, `money-in-motion/sources/REVIEW_${s.toUpperCase()}.md`]),
  'capital-pipelines/CORPORATE_UMBRELLAS_REPLAY.md', ...['loans', 'assignments', 'licenses', 'governors', 'footprint']
    .flatMap(s => [`capital-pipelines/records/umbrella-${s}.json`, `capital-pipelines/sources/UMBRELLA_${s.toUpperCase()}.md`]),
];

function loopback(input) {
  const u = new URL(input);
  assert.ok(['127.0.0.1', '[::1]', 'localhost'].includes(u.hostname) && /^https?:$/.test(u.protocol)
    && !u.username && !u.password && !u.hash && !u.search, `Expected a loopback site base: ${input}`);
  if (!u.pathname.endsWith('/')) u.pathname += '/';
  return u;
}

// Use the archive inventories as the oracle, not copies in public/ or dist/.
// Seals also let us check an offered ZIP without requiring any ZIP to be published.
async function archiveDigests() {
  const index = new Map();
  for (const name of (await fs.readdir(evidence)).filter(n => n.endsWith('.sha256'))) {
    for (const line of (await fs.readFile(path.join(evidence, name), 'utf8')).split(/\r?\n/)) {
      const m = /^([0-9a-f]{64})  ((?:docs|evidence)\/.+|data\/out\/.+\.zip)$/.exec(line);
      if (!m) continue;
      const file = path.posix.basename(m[2]);
      if (!index.has(file)) index.set(file, new Set());
      index.get(file).add(m[1]);
    }
  }
  return index;
}

// The map headings and the zero/missing example come from the sealed findings,
// not from the website's component code or an API response.
async function mapFacts(digests) {
  async function json(file) {
    const body = await fs.readFile(path.join(evidence, file));
    assert.deepEqual([...digests.get(file)], [createHash('sha256').update(body).digest('hex')], file);
    return JSON.parse(body);
  }
  const data = await json('w8-site.json');
  const { ranking } = await json('w8-geography.json');
  const { geography } = await json('w8-evictions.json');
  const first = data.squeeze.ranking.find(row => row.rank === 1).areaId;
  const leader = data.areas.find(area => area.id === first).label;
  const tract = 't:42101000403';
  const observation = id => data.squeeze.layers.find(layer => layer.id === id).observations.find(row => row.areaId === tract).value;
  assert.ok(data.mail.city.city.parcelSharePct > 50);
  assert.equal(observation('filing-count'), 0);
  assert.equal(observation('filing-rate'), null);
  return { tract, data, headings: {
    rentals: /out-of-city mailing addresses more common for rentals/i,
    mail: /most.*Philadelphia mailing address/i,
    pressure: new RegExp(`${leader}.*first.*${ranking.eligible} neighborhoods`, 'i'),
    filings: new RegExp(`${geography.city_filings.toLocaleString('en-US')}.*${geography.coverage.mapped_filings.toLocaleString('en-US')}.*tract`, 'i'),
  } };
}

async function checkDownloads(request, downloads, digests) {
  for (const [url, file] of downloads) {
    const hashes = digests.get(file);
    assert.equal(hashes?.size, 1, `Missing or ambiguous archived digest for ${file} (${url})`);
    // APIRequestContext does not go through the browser route guard. Never follow a redirect.
    const response = await request.get(url, { maxRedirects: 0 });
    try {
      assert.equal(response.status(), 200, url);
      assert.equal(createHash('sha256').update(await response.body()).digest('hex'), [...hashes][0], `Wrong bytes: ${url}`);
    } finally { await response.dispose(); }
  }
}

async function collectDownloads(scope, site, downloads) {
  const links = await scope.locator('a[href]').evaluateAll(as => as.map(a => [a.href, a.getAttribute('download')]));
  for (const [href, download] of links) {
    const u = new URL(href);
    if (u.origin !== site.origin) continue; // Publisher citations are links, not requests to make.
    const file = path.posix.basename(decodeURIComponent(u.pathname));
    if (download === null && (!path.posix.extname(file) || /\.html?$/i.test(file))) continue;
    assert.ok(u.pathname.startsWith(site.pathname), `Download escapes site base: ${u}`);
    u.hash = '';
    downloads.set(u.href, path.posix.extname(file) ? file : download);
  }
}

async function guardNetwork(context, site) {
  const errors = [];
  context.on('page', page => {
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', message => {
      if (message.type() !== 'error') return;
      errors.push(`Console error at ${message.location().url || page.url()}: ${message.text()}`);
    });
  });
  context.on('request', r => {
    if (/^https?:/.test(r.url()) && new URL(r.url()).origin !== site.origin) errors.push(`Off-origin: ${r.url()}`);
  });
  const icon = new URL('favicon.svg', site).href;
  const iconResponse = await context.request.get(icon, { maxRedirects: 0 });
  assert.equal(iconResponse.status(), 200);
  assert.match(await iconResponse.text(), /<svg\b/);
  await iconResponse.dispose();
  context.on('requestfailed', r => {
    // The immediate legacy redirect can cancel an in-flight icon request.
    if (r.url() === icon && r.failure()?.errorText === 'net::ERR_ABORTED') return;
    errors.push(`${r.failure()?.errorText}: ${r.url()}`);
  });
  context.on('response', r => { if (r.status() >= 400) errors.push(`${r.status()}: ${r.url()}`); });
  await context.route('**/*', r => new URL(r.request().url()).origin === site.origin ? r.continue() : r.abort());
  await context.routeWebSocket('**/*', socket => {
    if (new URL(socket.url().replace(/^ws/, 'http')).origin === site.origin) socket.connectToServer();
    else { errors.push(`Off-origin socket: ${socket.url()}`); socket.close(); }
  });
  return errors;
}

const nav = (page, name) => page.getByRole('navigation', { name, exact: true });
const hrefs = links => links.evaluateAll(as => as.map(a => a.href));
const focused = locator => locator.evaluate(el => el === document.activeElement);

async function visibleFocus(locator) {
  assert.ok(await locator.evaluate(el => {
    const r = el.getBoundingClientRect();
    const css = getComputedStyle(el);
    return el === document.activeElement && el.matches(':focus-visible') && r.width > 0 && r.height > 0
      && r.bottom > 0 && r.top < innerHeight && r.right > 0 && r.left < innerWidth
      && (css.boxShadow !== 'none' || (css.outlineStyle !== 'none' && parseFloat(css.outlineWidth) > 0));
  }), `Missing visible keyboard focus on ${locator}`);
}

// Don't use locator.focus() or locator.press(): both would skip the actual tab order.
async function tabTo(page, target, key = 'Tab') {
  await target.waitFor({ state: 'visible' });
  const limit = 3 + await page.locator('a[href], button, input, summary, select, textarea, [tabindex]').count();
  for (let i = 0; i < limit; i++) {
    if (await focused(target)) return visibleFocus(target);
    await page.keyboard.press(key);
  }
  assert.fail(`Not reachable with Tab: ${target} on ${page.url()}`);
}

async function noOverflow(page, width) {
  const actual = await page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth));
  assert.ok(actual <= width, `${actual}px document on ${width}px viewport: ${page.url()}`);
}

// Measure on arrival, before tabbing, clicking a fragment, or scrolling to an illustration.
async function checkOpening(page) {
  const ownership = page.locator('article[data-reader-story] #ownership');
  const heading = ownership.getByRole('heading', { level: 2, name: 'The short answer', exact: true });
  const list = heading.locator('xpath=following-sibling::*[1]').and(ownership.getByRole('list')).and(ownership.locator('[data-takeaways]'));
  assert.ok(await list.isVisible(), 'The short answer must lead directly into the takeaway list');
  assert.deepEqual(await ownership.locator('[data-takeaways], [data-philly-locator]').evaluateAll(els =>
    els.map(el => el.hasAttribute('data-takeaways') ? 'list' : 'locator')), ['list', 'locator']);
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const { width, height } = page.viewportSize();
  assert.deepEqual(await page.evaluate(() => [scrollY, innerWidth, innerHeight]), [0, width, height], 'Expected the opening viewport');
  const items = list.getByRole('listitem');
  assert.equal(await items.count(), 3);
  for (const [i, [name, target]] of [['Property value', '#address-comparison'], ['Home sales', '#buyers'], ['Housing complaints', '#residents']].entries()) {
    const link = items.nth(i).getByRole('link', { name, exact: true });
    assert.equal(await link.getAttribute('href'), target);
    const start = await link.boundingBox(); // The linked label starts the item. Its whole paragraph need not fit.
    assert.ok(start && start.width > 0 && start.height > 0 && start.y >= 0 && start.y < height && start.x >= 0 && start.x + start.width <= width,
      `Takeaway ${i + 1} does not start in the opening ${width}×${height} viewport (${JSON.stringify(start)})`);
  }
  await noOverflow(page, width);
}

async function checkShare(page, site, root) {
  const meta = name => page.locator(`head meta[property="og:${name}"]`).getAttribute('content');
  const [title, description, image, alt, type, url] = await Promise.all(['title', 'description', 'image', 'image:alt', 'type', 'url'].map(meta));
  assert.equal(title, 'Who owns Philly? | A Philadelphia property investigation');
  assert.equal(description, 'A visual guide to who holds Philadelphia property, who buys it and what the public records can tell residents.');
  assert.equal(alt, 'Who owns Philly? A Philadelphia property records guide to owners, buyers and lenders.');
  assert.equal(title, await page.title());
  assert.equal(description, await page.locator('head meta[name="description"]').getAttribute('content'));
  assert.equal(type, 'article');
  assert.equal(await meta('image:type'), 'image/png');
  assert.equal(await page.locator('meta[name="twitter:image:alt"]').getAttribute('content'), alt);
  assert.equal(await page.locator('meta[name="twitter:card"]').getAttribute('content'), 'summary_large_image');
  const canonical = new URL(url);
  assert.equal(canonical.pathname + canonical.search + canonical.hash, root.pathname);
  assert.equal(await page.locator('head link[rel="canonical"]').getAttribute('href'), canonical.href);
  const published = new URL(image);
  assert.equal(published.origin, canonical.origin);
  assert.ok(/^https?:$/.test(published.protocol));
  assert.equal(published.pathname, new URL('who-owns-philly.png', site).pathname);
  // OG URLs name the publication host. Verify its asset on this build, not on GitHub or the live site.
  const local = new URL(site.origin);
  local.pathname = published.pathname;
  const response = await page.request.get(local.href, { maxRedirects: 0 });
  try {
    assert.equal(response.status(), 200, local.href);
    assert.match(response.headers()['content-type'] || '', /^image\/png\b/i, local.href);
    const png = await response.body();
    assert.equal(png.subarray(0, 8).toString('hex'), '89504e470d0a1a0a', `Not a PNG: ${local.href}`);
    assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], [1200, 630], 'Social card dimensions');
  } finally { await response.dispose(); }
}

async function checkNavigation(page, root, site) {
  const main = page.getByRole('main');
  assert.equal(await main.count(), 1);
  await page.keyboard.press('Tab');
  const skip = page.getByRole('link', { name: /^skip.*(?:main|content)/i });
  await visibleFocus(skip);
  assert.equal(await skip.getAttribute('href'), `#${await main.getAttribute('id')}`);
  await page.keyboard.press('Enter');
  assert.ok(await focused(main), `Skip link did not move focus to main on ${root}`);

  const crumbs = nav(page, 'Breadcrumb');
  const current = crumbs.locator('[aria-current="page"]');
  assert.ok(await current.isVisible() && (await current.innerText()).trim());
  const ancestors = [new URL('explorations/', site).href];
  assert.deepEqual(await hrefs(crumbs.getByRole('link', { name: /\S/ })), ancestors, 'Breadcrumb ancestors');
  assert.ok((await crumbs.innerText()).trim().endsWith((await current.innerText()).trim()), 'Current breadcrumb must come last');

  assert.equal((await current.innerText()).trim(), headline);
  assert.deepEqual(await hrefs(main.getByRole('link', { name: 'Philly home', exact: true })), [site.href]);
  const contents = nav(page, 'Story topics');
  const links = contents.getByRole('link', { name: /\S/ });
  const urls = topics.map(([id]) => new URL(`#${id}`, root).href);
  assert.deepEqual(await links.evaluateAll(as => as.map(a => a.getAttribute('href'))), topics.map(([id]) => `#${id}`));
  assert.deepEqual(await links.allInnerTexts(), topics.map(([, label]) => label));
  assert.equal(await contents.locator('[aria-current="page"]').count(), 0);
  assert.equal(await main.locator('a[rel~="next"], a[rel~="prev"]').count(), 0);
  await tabTo(page, links.first());
  for (let i = 1; i < urls.length; i++) {
    await page.keyboard.press('Tab');
    await visibleFocus(links.nth(i));
  }
  // Use real input, not page.goto(hash): the table of contents must work without a router.
  await tabTo(page, links.nth(1), 'Shift+Tab');
  await page.keyboard.press('Enter');
  await page.waitForURL(urls[1]);
  for (const [i, url] of urls.entries()) {
    await links.nth(i).click();
    await page.waitForURL(url);
    assert.ok(await page.locator(`#${topics[i][0]}:target`).evaluate(el => {
      const r = el.getBoundingClientRect();
      return r.bottom > 0 && r.top < innerHeight;
    }), `Topic link did not scroll to ${url}`);
  }
}

const charts = [
  {
    chapter: 'ownership', title: "The top fifth holds more than half of Philadelphia's housing value",
    source: 'Source: Philadelphia Office of Property Assessment, file last modified November 23, 2026; downloaded December 2, 2026.',
    rows: [['Street addresses', '37.5%'], ['Assessed value of all private property', '62.5%'],
      ['Assessed value of housing alone', '54.8%'], ['Assessed value after removing the 100 most valuable sites', '60.0%']],
  },
  {
    chapter: 'buyers', title: 'Companies made more than a quarter of the recent home purchases we could compare',
    source: 'Source: Philadelphia Department of Records, deeds through October 16, 2026.',
    rows: [['2015', '19.1%'], ['2025', '28.1%'], ['2026', '27.4%']],
  },
  {
    chapter: 'residents', title: 'These owners drew a larger share of complaints than their share of properties',
    caption: /ranked owners by their 2024 complaints and followed the top 10% into the next year/i,
    source: 'Source: Philadelphia property accounts and 311 housing complaints from 2024 and 2025.',
    rows: [['Residential accounts', '22.7%'], ['Housing complaints in 2025', '40.6%']],
  },
  {
    chapter: 'residents', title: 'About a quarter of comparable complaints had a citation within 90 days',
    caption: /separate comparison.*similar share of complaints in both groups.*ranked owners using both years/i,
    source: 'Source: Philadelphia 311 reports from 2024 and 2025 and same-case citations from Licenses and Inspections through March 31, 2026.',
    rows: [['Portfolios with the most reports (top 10%)', '28.4%'], ['Owners with one property address', '26.1%']],
  },
];
async function checkStory(page, root, downloads, data, width) {
  const story = page.getByRole('main').locator('article[data-reader-story]');
  assert.equal(await story.count(), 1);
  assert.equal(await page.locator('h1').count(), 1);
  assert.ok(await story.locator('#ownership').getByRole('heading', { level: 1, name: headline, exact: true }).isVisible());
  assert.deepEqual(await story.locator('section[data-reader-chapter], details#neighborhood-maps').evaluateAll(els =>
    els.map(el => [el.id, el.dataset.readerChapter ?? null])), topics.slice(0, -1).map(([id]) => [id, chapters.includes(id) ? id : null]));
  const map = story.locator('details#neighborhood-maps[open]');
  assert.ok(await map.isVisible());
  assert.equal(await map.evaluate(el => el.closest('[data-reader-chapter], #methodology') === null), true);
  assert.deepEqual(await page.locator('[id]').evaluateAll(els => {
    const ids = els.map(el => el.id);
    return ids.filter((id, i) => ids.indexOf(id) !== i);
  }), [], 'Ambiguous fragment IDs');
  assert.equal(await page.locator('[role="tab"], [role="tablist"], [role="tabpanel"], [data-w8]').count(), 0, 'Old report widgets on the reader');
  for (const [i, id] of chapters.entries()) {
    const chapter = story.locator(`#${id}`);
    assert.ok(await chapter.getByRole('heading', { level: 2, name: chapterHeadings[i], exact: true }).isVisible(), `Missing chapter heading: ${id}`);
    assert.doesNotMatch(await chapter.innerText(), /\b(?:wave\s*\d+|w[5-8][-_:]|audits?|checksums?|sha-?256|receipts?|manifests?|replay|sealed (?:release|edition|bundle)|synthetic test)\b/i);
    const expected = charts.filter(chart => chart.chapter === id);
    const bars = chapter.locator('figure.percent-bars');
    assert.equal(await bars.count(), expected.length, `Number of bar charts in #${id}`);
    for (const [j, chart] of expected.entries()) {
      const named = chapter.getByRole('figure', { name: chart.title, exact: true });
      await checkChart(bars.nth(j).and(named), chart);
    }
    if (id === 'residents') await checkReadingOrder(await bars.all(), width, 'Resident charts');
  }
  const assessment = story.locator('#ownership details#assessment-check');
  await checkStoryFold(page, assessment, width, 'How we checked the assessment year', [/2027 assessments take effect January 1, 2027/i,
    /matched the 2027 assessments/i, /four private accounts had no match/i, /cannot assign .*single tax year/i]);
  const law = story.locator('#transparency').getByRole('complementary', { name: 'What renters can expect next' });
  assert.ok(await law.isVisible());
  const lawCopy = (await law.innerText()).replace(/\s+/g, ' ');
  assert.match(lawCopy, /Safe Healthy Homes Act took effect November 1, 2026/i);
  assert.match(lawCopy, /first report[^.]*by December 31, 2027/i);
  assert.match(lawCopy, /must name owners[^.]*serious hazards or orders to shut down/i);
  const locator = story.locator('#ownership [data-philly-locator]');
  assert.ok(await locator.getByRole('img', { name: /Philadelphia neighborhoods/i }).isVisible());
  const ringCount = data.areas.filter(a => a.geography === 'Neighborhood').reduce((n, a) => n + a.geometry.coordinates.length, 0);
  assert.equal((await locator.locator('path#locator-polygons').getAttribute('d')).match(/M/gi)?.length, ringCount, 'Locator is missing neighborhood boundaries');
  await locator.getByRole('link', { name: 'Explore the map Philadelphia neighborhoods', exact: true }).click();
  await page.waitForURL(new URL('#neighborhood-maps', root).href);

  const buyers = story.locator('#buyers');
  assert.ok(await buyers.locator('figure img[src$="/money-tracts.svg"]').isVisible(), 'Housing map should not require opening a panel');
  const plate = buyers.getByRole('figure').filter({ has: page.locator('img[src$="/money-tracts.svg"]') });
  await checkStoryFold(page, plate.locator('details#tract-check'), width, 'How we checked the tract lists', [/same eligible tracts/i, /two lists share 11 tracts/i]);
  await checkBuyerFigures(buyers, width);
  const fold = buyers.locator('details').filter({ has: page.locator('img[src$="/money-platforms.svg"]') });
  if (await fold.count()) {
    await tabTo(page, fold.locator(':scope > summary'));
    if (!await fold.evaluate(d => d.open)) await page.keyboard.press('Enter');
    assert.ok(await fold.evaluate(d => d.open), 'Could not open company maps with the keyboard');
    await noOverflow(page, width);
  }
  const found = new Set();
  for (const image of await buyers.locator('figure img:visible').all()) {
    const src = await image.evaluate(el => el.currentSrc || el.src);
    const file = path.posix.basename(new URL(src).pathname);
    if (!figures.includes(file)) continue;
    assert.equal(src, new URL(`methodology/figures/${file}`, root).href, 'Use the archived map');
    assert.equal(await image.evaluate(el => Boolean(el.closest('details#methodology, details#neighborhood-maps'))), false);
    assert.ok((await image.getAttribute('alt'))?.trim(), `No map alt text: ${file}`);
    await image.scrollIntoViewIfNeeded(); // Load a lazy image, even at phone size without JS.
    await image.evaluate(el => el.decode());
    assert.ok(await image.evaluate(el => el.naturalWidth > 0 && el.naturalHeight > 0));
    const figure = image.locator('xpath=ancestor::figure[1]');
    const caption = figure.locator('figcaption');
    assert.ok(await caption.isVisible() && (await caption.innerText()).trim(), `Missing map caption: ${file}`);
    assert.ok((await hrefs(figure.getByRole('link', { name: /\S/ }))).includes(src), `No link to full-size ${file}`);
    downloads.set(src, file);
    found.add(file);
  }
  assert.deepEqual(found, new Set(figures), 'Both archived map plates must be reachable');
}

async function checkStoryFold(page, detail, width, label, facts) {
  assert.equal(await detail.count(), 1, `Missing disclosure: ${detail}`);
  assert.equal(await detail.evaluate(d => d.open), false, `Should start closed: ${detail}`);
  const summary = detail.locator(':scope > summary');
  const body = detail.locator(':scope > p:visible');
  assert.equal((await summary.innerText()).trim(), label);
  assert.equal(await body.count(), 0, `Disclosed text already visible: ${label}`);
  await tabTo(page, summary);
  await page.keyboard.press('Enter');
  assert.ok(await detail.evaluate(d => d.open), `Enter did not open ${detail}`);
  const copy = (await body.allInnerTexts()).join(' ').replace(/\s+/g, ' ');
  for (const fact of facts) assert.match(copy, fact, `Missing ${fact} inside ${detail}`);
  await noOverflow(page, width);
  await page.keyboard.press('Space');
  assert.equal(await detail.evaluate(d => d.open), false, `Space did not close ${detail}`);
  assert.equal(await body.count(), 0, `Disclosed text still visible: ${label}`);
}

// Compare rendered boxes, not grid classes. Wide layouts can align cards of different heights.
async function checkReadingOrder(items, width, label) {
  const boxes = await Promise.all(items.map(item => item.boundingBox()));
  assert.ok(boxes.every(b => b && b.width > 0 && b.height > 0), `Hidden ${label}`);
  for (let i = 1; i < boxes.length; i++) {
    const a = boxes[i - 1], b = boxes[i];
    if (width === 1280) {
      assert.ok(a.x + a.width <= b.x + 1 && a.y < b.y + b.height && b.y < a.y + a.height, `${label} should share a row on desktop`);
    } else {
      assert.ok(a.y + a.height <= b.y + 1, `${label} should stack in reading order on phones`);
    }
  }
}

// A fixed-height card or narrow inner column can clip labels without overflowing the document.
async function checkFigureFit(figure) {
  const problem = await figure.evaluate(root => {
    const bounds = root.getBoundingClientRect();
    for (const el of [root, ...root.querySelectorAll('*')]) {
      const box = el.getBoundingClientRect();
      if (!box.width || !box.height) continue;
      const css = getComputedStyle(el);
      if (box.left < Math.max(0, bounds.left) - 1 || box.right > Math.min(innerWidth, bounds.right) + 1 ||
          (css.overflowX !== 'visible' && el.clientWidth && el.scrollWidth > el.clientWidth + 1) ||
          (css.overflowY !== 'visible' && el.clientHeight && el.scrollHeight > el.clientHeight + 1)) {
        return `Clipped ${el.tagName}: ${el.textContent.trim().slice(0, 80)}`;
      }
      if ([...el.childNodes].some(n => n.nodeType === Node.TEXT_NODE && n.textContent.trim()) && parseFloat(css.fontSize) < 12) {
        return `Figure text smaller than 12px: ${el.textContent.trim().slice(0, 80)}`;
      }
    }
    return null;
  });
  assert.equal(problem, null, `${figure}: ${problem}`);
}

async function checkBuyerFigures(buyers, width) {
  const figures = [
    {
      id: 'financing', type: 'financing', title: 'How a lender can finance a rowhome without owning it', drawing: '.record-flow', parts: '.record-step',
      blocks: [
        [/An LLC buys the home$/, /deed names the company as the buyer/i],
        [/A lender finances the buyer$/, /Kiavi, formerly LendingHome, appeared on 1,642 mortgages across 926 company borrower names/i],
        [/The lender can transfer the debt$/, /49 transfers from Kiavi or LendingHome to LHOME trusts and 189 from Commercial Lender LLC to Toorak Capital Partners/i],
      ],
      limit: /a shared lender shows a financing pipeline, not common ownership/i,
      note: /rights to the debt, not the home.*no shared loan number ties these transfers to a specific mortgage/i,
    },
    {
      id: 'record-checks', type: 'resales', title: 'Quick resales: what the prices and building permits show', drawing: '.resale-parts', parts: 'div',
      blocks: [
        [/^Median price jump$/, /180 days\s+\$70,000.*365 days\s+\$102,000/i],
        [/^Building permits between sales$/, /89% of resales within a year, we found no record of the City issuing a building permit for that home between purchase and resale.*1,870 of the 2,093 resales we checked/i],
      ],
      limit: /price jump is not net profit, and cosmetic work does not always require a permit/i,
      note: /leaves out repairs, taxes and closing costs.*small groups[^.]*weren.t clearly more likely to draw a complaint or citation/i,
    },
  ];
  for (const spec of figures) {
    const figure = buyers.locator(`figure#${spec.id}[data-story-figure="${spec.type}"]`).and(buyers.getByRole('figure', { name: spec.title, exact: true }));
    assert.ok(await figure.isVisible(), `Missing named ${spec.type} figure at #${spec.id}`);
    assert.ok(await figure.locator('figcaption').getByRole('heading', { level: 3, name: spec.title, exact: true }).isVisible());
    const drawing = figure.locator(spec.drawing);
    const parts = await drawing.locator(`:scope > ${spec.parts}`).all();
    assert.equal(parts.length, spec.blocks.length);
    for (const [i, [name, facts]] of spec.blocks.entries()) {
      assert.ok(await parts[i].getByRole('heading', { level: 4, name }).isVisible(), `Missing ${spec.type} label: ${name}`);
      const text = (await parts[i].innerText()).replace(/\s+/g, ' ');
      assert.match(text, facts);
      const accessible = await parts[i].ariaSnapshot();
      for (const value of text.match(/\$?\d[\d,]*%?/g) || []) assert.ok(accessible.includes(value), `${value} missing from accessible ${spec.type} text`);
    }
    await checkReadingOrder(parts, width, `${spec.type} panels`);
    const limit = figure.locator(`${spec.drawing} + p.graphic-limit`);
    assert.ok(await limit.isVisible());
    assert.match(await limit.innerText(), spec.limit);
    const [art, caveat] = await Promise.all([drawing.boundingBox(), limit.boundingBox()]);
    assert.ok(caveat.y >= art.y + art.height - 1, `Place the ${spec.type} caveat below the drawing`);
    const note = figure.locator('.graphic-note');
    assert.ok(await note.isVisible());
    assert.match((await note.innerText()).replace(/\s+/g, ' '), spec.note);
    assert.match(await figure.innerText(), /Sources?: Philadelphia Department of Records,[^.]*2018 through October 16, 2026/i);
    await checkFigureFit(figure);
  }

  // Measure painted lengths. Correct labels or inline styles alone do not prove the reader sees the comparison.
  const prices = buyers.locator('figure#record-checks[data-story-figure="resales"] .resale-parts > div').first();
  const tracks = prices.locator('.spread-label + .spread-track[aria-hidden="true"]');
  assert.equal(await tracks.count(), 2);
  const boxes = [];
  for (const [i, [days, amount]] of [[180, 70000], [365, 102000]].entries()) {
    const track = tracks.nth(i);
    const label = track.locator('xpath=preceding-sibling::*[1]');
    assert.equal((await label.innerText()).replace(/\s+/g, ' ').trim(), `Resold within ${days} days $${amount.toLocaleString('en-US')}`);
    const [background, fill] = await Promise.all([track.boundingBox(), track.locator(':scope > span').boundingBox()]);
    assert.ok(background?.width > 0 && background.height > 0 && fill?.height > 0 && fill.width > 0, `Missing resale bar for ${days} days`);
    assert.ok(Math.abs(fill.x - background.x) <= 1, `Resale bar for ${days} days starts off its baseline`);
    assert.ok(Math.abs(fill.width / background.width - amount / 102000) < 0.005, `Wrong rendered bar length for ${days} days`);
    boxes.push(background);
  }
  assert.ok(Math.abs(boxes[0].width - boxes[1].width) <= 1 && Math.abs(boxes[0].x - boxes[1].x) <= 1,
    'The resale bars must use a common scale and baseline');
}

async function checkChart(figure, chart) {
  assert.ok(await figure.locator('figcaption').isVisible());
  assert.ok(await figure.locator('figcaption').getByRole('heading', { level: 3, name: chart.title, exact: true }).isVisible());
  if (chart.caption) assert.match((await figure.locator('figcaption').innerText()).replace(/\s+/g, ' '), chart.caption);
  await checkFigureFit(figure);
  const source = figure.locator('ul ~ p.chart-source');
  assert.ok(await source.isVisible(), 'Expected a source and date below the chart rows');
  assert.equal((await source.innerText()).trim(), chart.source);
  assert.ok((await figure.ariaSnapshot()).includes(chart.source), 'Chart source missing from accessible text');
  const rows = figure.getByRole('listitem');
  assert.equal(await rows.count(), chart.rows.length);
  for (const [i, [label, value]] of chart.rows.entries()) {
    const row = rows.nth(i);
    const width = await row.locator('[aria-hidden="true"] [style*="width"]').evaluate(el => el.style.width);
    assert.match(width, /^\d+(?:\.\d+)?%$/);
    assert.equal(parseFloat(width), parseFloat(value), `Wrong bar width for ${label}`);
    assert.equal((await row.locator('.bar-label > span').innerText()).trim(), label);
    assert.equal((await row.locator('strong').innerText()).trim(), value);
    for (const text of [await row.innerText(), await row.ariaSnapshot()]) {
      assert.ok(text.includes(label) && text.includes(value), `Missing chart text: ${label} ${value}`);
    }
  }
}

// Compare each map/table value with the signed public receipt at its own geography.
async function checkMapTables(detail, data) {
  const picker = detail.getByRole('combobox', { name: 'Map topic' });
  const rows = detail.locator('[data-map-view] table').first().locator('tbody tr');
  const tiers = data.mail.tiers.filter(tier => !tier.id.startsWith('country:'));
  const fmt = (value, unit) => !Number.isFinite(value) ? 'Unavailable' : unit === 'USD'
    ? value.toLocaleString('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: 0, maximumFractionDigits: 2 })
    : unit === 'percent' ? (value === 100 ? '100%' : `${value.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%`)
    : unit === 'percentage points' ? `${value.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} percentage points`
    : value.toLocaleString('en-US', { maximumFractionDigits: 4 }) + (unit === 'count' ? '' : ` ${unit}`);
  async function values(geography, byId, unit) {
    const expected = data.areas.filter(a => a.geography === geography).map(a => [a.label, fmt(byId.get(a.id), unit)]);
    const actual = await rows.evaluateAll(rs => rs.map(r => [r.cells[0].textContent, r.cells[1].textContent]));
    assert.deepEqual(actual.sort(), expected.sort());
    assert.doesNotMatch(await detail.locator('[data-map-view]').textContent(), /\b(?:w[5-8][_-]|[a-z]\d{5}_[a-z]\d{3}|month_rate|private_screen_llc|exempt_building)/i);
  }
  await picker.selectOption('rentals');
  const licensed = data.squeeze.layers.find(l => l.id === 'licensed-outside-philadelphia');
  await values(licensed.geography, new Map(licensed.observations.map(o => [o.areaId, o.value])), 'percent');
  await picker.selectOption('mail');
  const city = detail.locator('[data-map-view]');
  assert.match(await city.locator('figcaption').innerText(), /1\.0% to 100%/);
  const gardens = data.areas.find(a => a.geography === 'Neighborhood' && a.label === 'Academy Gardens');
  await detail.getByLabel('Neighborhood to inspect').selectOption(gardens.id);
  assert.match(await city.locator('.w8-detail').innerText(), /Academy Gardens[\s\S]*91\.0%/);
  const shape = city.locator('svg path[aria-pressed="true"]');
  assert.equal(await shape.getAttribute('aria-label'), 'Academy Gardens: 91.0%');
  assert.equal(await shape.locator('title').textContent(), 'Academy Gardens: 91.0%');
  assert.match(await city.innerText(), /Includes all Philadelphia mailing addresses/);
  assert.doesNotMatch(await city.innerText(), /Subtotal of/);
  for (const tier of tiers) {
    await detail.getByLabel('Mail destination', { exact: true }).selectOption(tier.id);
    for (const [key, unit] of [['parcels', 'count'], ['dollars', 'USD'], ['parcelSharePct', 'percent'], ['dollarSharePct', 'percent']]) {
      await detail.getByLabel('Mail measure').selectOption(key);
      await values('Neighborhood', new Map(data.mail.neighborhoods.map(r => [r.areaId, r.tiers[tier.id]?.[key]])), unit);
    }
  }
  for (const topic of ['pressure', 'filings']) {
    await picker.selectOption(topic);
    for (const layer of data.squeeze.layers.filter(l => (l.geography === 'Neighborhood') === (topic === 'pressure'))) {
      await detail.getByLabel(topic === 'pressure' ? 'Neighborhood measure' : 'Filing measure').selectOption(layer.id);
      await values(layer.geography, new Map(layer.observations.map(o => [o.areaId, o.value])), layer.unit);
    }
  }
}

// A bounding box center can land outside a concave tract. Hit-test a point on an
// unselected boundary, then use the actual mouse/touch device rather than dispatchEvent.
async function clickBoundary(page, detail, data, width) {
  const svg = detail.getByRole('group', { name: /map$/i });
  await svg.scrollIntoViewIfNeeded();
  const point = await svg.evaluate(svg => {
    const r = svg.getBoundingClientRect();
    for (let y = Math.ceil(Math.max(0, r.top)) + 2; y < Math.min(r.bottom, innerHeight); y += 4) {
      for (let x = Math.ceil(Math.max(0, r.left)) + 2; x < Math.min(r.right, innerWidth); x += 4) {
        const el = document.elementFromPoint(x, y);
        if (el?.matches('path[role="button"][aria-pressed="false"]') && svg.contains(el)
          && [[-3, 0], [3, 0], [0, -3], [0, 3]].every(([dx, dy]) => document.elementFromPoint(x + dx, y + dy) === el)) {
          return { x, y, label: el.getAttribute('aria-label') };
        }
      }
    }
  });
  assert.ok(point?.label, 'No clickable, unselected map boundary in the viewport');
  if (width === 360) await page.touchscreen.tap(point.x, point.y);
  else await page.mouse.click(point.x, point.y);
  const active = svg.locator('path[aria-pressed="true"]');
  assert.equal(await active.getAttribute('aria-label'), point.label, 'Pointer did not select the boundary');
  const id = await detail.getByRole('combobox', { name: /to inspect/i }).inputValue();
  const selected = data.areas.find(a => a.id === id);
  assert.ok(selected && point.label.startsWith(`${selected.label}:`), 'Area menu does not match the clicked boundary');
  assert.ok(await detail.locator('.w8-detail').getByRole('heading', { name: selected.label, exact: true }).isVisible());
}

async function checkMap(page, detail, map, js, width) {
  const picker = detail.getByRole('combobox', { name: 'Map topic' });
  assert.ok(await detail.locator('[data-map-atlas]').isVisible());
  assert.ok(await detail.locator('a[data-map-receipt]').isVisible());
  if (!js) {
    assert.equal(await picker.count(), 0);
    for (const name of Object.values(map.headings)) assert.ok(await detail.getByRole('heading', { name }).isVisible());
    await tabTo(page, detail.locator(':scope > summary'));
    return;
  }
  await tabTo(page, picker);
  assert.deepEqual(await picker.locator('option').evaluateAll(ns => ns.map(n => n.value)), ['rentals', 'mail', 'pressure', 'filings']);
  assert.equal(await picker.inputValue(), 'rentals');
  for (const id of ['rentals', 'mail', 'pressure', 'filings']) {
    if (id === 'mail') await picker.selectOption(id);
    if (id === 'pressure') await page.keyboard.press('h'); // Exercise native keyboard type-ahead.
    if (id === 'filings') await picker.selectOption(id); // End is not a select shortcut on every platform.
    assert.equal(await picker.inputValue(), id);
    for (const [topic, name] of Object.entries(map.headings)) {
      assert.equal(await detail.getByRole('heading', { name }).isVisible(), topic === id, `${id}: ${name}`);
    }
    assert.ok(await detail.getByRole('group', { name: /map$/i }).isVisible());
    await noOverflow(page, width);
  }
  if (width === 1280) await checkMapTables(detail, map.data);
  const boundaries = detail.locator('svg path[role="button"]');
  await tabTo(page, detail.locator('svg path[role="button"][tabindex="0"]'));
  await page.keyboard.press('End');
  await page.keyboard.press('Enter');
  assert.equal(await boundaries.last().getAttribute('aria-pressed'), 'true');
  await clickBoundary(page, detail, map.data, width);
  const measure = detail.getByRole('combobox', { name: 'Filing measure' });
  const area = detail.getByRole('combobox', { name: /census tract to inspect/i });
  for (const [id, expected] of [['filing-count', /: 0$/], ['filing-rate', /: Unavailable$/]]) {
    await measure.selectOption(id);
    await area.selectOption(map.tract);
    const info = detail.locator('.w8-detail');
    assert.ok(await info.getByRole('heading', { name: /42101000403/ }).isVisible());
    assert.match(await info.locator('p').first().innerText(), expected);
  }
  const tableToggle = detail.locator('[data-map-view] summary').filter({ hasText: /^Area table \(/ });
  await tabTo(page, tableToggle);
  await page.keyboard.press('Enter');
  assert.ok(await detail.getByRole('table').isVisible(), 'Area table should be readable without clicking a boundary');
  await noOverflow(page, width);
  await page.keyboard.press('Space');
  await tabTo(page, detail.locator(':scope > summary'), 'Shift+Tab');
}

const trustDates = [
  'We downloaded the City’s property assessments and rental licenses on December 2, 2026.',
  'Deeds and mortgages: recordings through October 16, 2026.',
  'Housing complaints: January 1, 2024 through December 31, 2025.',
  'Code citations: through March 31, 2026.',
  'Pennsylvania company register: December 3, 2026.',
];
async function checkTrust(page) {
  const trust = page.locator('footer[data-reader-trust]');
  const help = page.locator('aside[data-reader-help]');
  for (const locator of [trust, help]) assert.ok(await locator.isVisible());
  for (const block of [help, trust]) assert.ok(await block.evaluate(el => {
    const article = document.querySelector('article[data-reader-story]');
    return !article.contains(el) && Boolean(article.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING);
  }), 'Reader help and trust notes should follow the story');
  assert.ok(await trust.locator('a[href="#methodology"]').isVisible());
  assert.ok(await page.getByRole('link', { name: /back to (?:the )?(?:top|start)/i }).and(page.locator('[href="#ownership"]')).isVisible());
  const trustCopy = await trust.innerText();
  assert.deepEqual((await trust.locator('li').allInnerTexts()).filter(text => /\d/.test(text)), trustDates);
  assert.deepEqual(trustCopy.match(/\d+/g), trustDates.join(' ').match(/\d+/g), 'Unexpected figure in the trust footer');
  assert.ok(await trust.getByRole('heading', { name: 'About this reporting', exact: true }).isVisible());
  assert.match(trustCopy, /AI tools helped write code and edit the text/i);
  const issue = trust.getByRole('link', { name: 'Spot an error or outdated record?', exact: true });
  assert.ok(await issue.isVisible());
  const [url] = (await hrefs(issue)).map(href => new URL(href));
  assert.equal(url.origin + url.pathname, 'https://github.com/h0rv/philly/issues/new');
  assert.equal(url.searchParams.get('title'), 'Who owns Philly? Correction');
  assert.ok(await help.getByRole('heading', { level: 2, name: 'Look up your own property and tax relief', exact: true }).isVisible());
  assert.doesNotMatch(await help.innerText(), /\d/, 'Unexpected figures in the utility box');
  const relief = 'https://www.phila.gov/services/payments-assistance-taxes/taxes/property-and-real-estate-taxes/get-real-estate-tax-relief/';
  for (const [name, dest] of [
    [/find your property/i, 'https://property.phila.gov/'], [/Homestead Exemption/, `${relief}get-the-homestead-exemption/`],
    [/Longtime Owner Occupants Program/, 'https://www.phila.gov/loop'], [/Real Estate Tax Freeze/, `${relief}#:~:text=freeze`],
    [/Owner-Occupied Payment Agreement/, 'https://www.phila.gov/oopa'],
  ]) {
    assert.deepEqual(await hrefs(help.getByRole('link', { name })), [dest], `Wrong City link for ${name}`);
  }
}

async function checkRepoLinks(article) {
  const repo = path.resolve(__dirname, '../../..');
  const prefix = 'https://github.com/h0rv/philly/blob/HEAD/';
  const links = await hrefs(article.locator('a[href]'));
  for (const note of ['map/PRIVATE_HOLDINGS.md', 'sources/W8_SECTORS.md', 'sources/W8_GEOGRAPHY_EXTENDED.md',
    'sources/W7_HOLDOUT.md', 'sources/W7_FUNNEL.md', 'sources/W6_HOMESTEAD.md', 'sources/W6_LAND.md', 'WAVE8_REPLAY.md']) {
    assert.ok(links.includes(`${prefix}explorations/who-owns-philly/docs/${note}`), `Missing methodology note: ${note}`);
  }
  for (const href of new Set(links.filter(url => url.startsWith(prefix)))) {
    const relative = decodeURIComponent(new URL(href).pathname.slice(new URL(prefix).pathname.length));
    const file = path.resolve(repo, relative);
    assert.ok(file.startsWith(repo + path.sep) && (await fs.stat(file)).isFile(), `Missing local file for ${href}`);
  }
}

async function checkMethods(page, root, width) {
  const methods = page.locator('details#methodology[data-reader-methods]');
  await checkRepoLinks(methods);
  const top = methods.locator(':scope > summary');
  assert.equal((await top.innerText()).trim(), 'Methodology, reproducibility & raw archives');
  await tabTo(page, top);
  if (await methods.evaluate(d => d.open)) await page.keyboard.press('Space');
  await page.keyboard.press('Enter');
  assert.ok(await methods.evaluate(d => d.open));
  const offered = new Set();
  const details = await methods.locator('details').all();
  assert.deepEqual((await Promise.all(details.map(d => d.getAttribute('id')))).sort(), [...methodIds].sort());
  for (const detail of details) {
    const summary = detail.locator(':scope > summary');
    assert.ok((await summary.innerText()).trim());
    await tabTo(page, summary);
    if (await detail.evaluate(d => d.open)) await page.keyboard.press('Space');
    assert.equal(await detail.evaluate(d => d.open), false);
    await page.keyboard.press('Enter');
    assert.ok(await detail.evaluate(d => d.open), 'Enter did not open the native disclosure');
    assert.ok((await detail.innerText()).trim() !== (await summary.innerText()).trim(), 'Empty disclosure');
    const links = detail.getByRole('link');
    assert.equal(await links.count(), await detail.getByRole('link', { name: /\S/ }).count(), 'Unnamed methodology link');
    for (const href of await hrefs(links)) {
      const u = new URL(href);
      assert.match(u.protocol, /^https?:$/, href);
      if (u.origin === root.origin) offered.add(u.href);
    }
    if (detail === details[0]) {
      await page.keyboard.press('Tab');
      await visibleFocus(links.first());
      await page.keyboard.press('Shift+Tab');
      await visibleFocus(summary);
    }
    await noOverflow(page, width);
    await page.keyboard.press('Space');
    assert.equal(await detail.evaluate(d => d.open), false, 'Space did not close the native disclosure');
  }
  for (const file of expectedFiles) assert.ok(offered.has(new URL(file, root).href), `Missing methodology download: ${file}`);
  await tabTo(page, top, 'Shift+Tab');
  await page.keyboard.press('Space');
  assert.equal(await methods.evaluate(d => d.open), false);
}

// Each default must work without JS. With JS, formerly distinct fragments on the
// buyers and methods pages (both called record-checks) must reach distinct targets.
const legacyRoutes = [
  ['money-in-motion/', '#buyers', ['#financing', '#record-checks']],
  ['residents/', '#residents', ['#myths']],
  ['transparency/', '#transparency', ['#record-limits']],
  ['methodology/', '#methodology', ['#holdings', '#conditions', '#purchases', ['#record-checks', '#resale-methods'],
    '#company-records', '#reproduce', '#neighborhood-maps', '?map=pressure#neighborhood-maps']],
  ['capital-pipelines/', '#financing', [['#sources', '#company-records']]],
];

async function redirectFallback(page, old, root, dest) {
  // Inspect the fallback in a detached document; only the real navigation below should redirect.
  const response = await page.request.get(old, { maxRedirects: 0 });
  try {
    assert.equal(response.status(), 200, old);
    assert.match(response.headers()['content-type'] || '', /^text\/html\b/i);
    const { refresh, links, canonical } = await page.evaluate(html => {
      const doc = new DOMParser().parseFromString(html, 'text/html');
      return {
        canonical: doc.querySelector('link[rel="canonical"]')?.href,
        refresh: [...doc.querySelectorAll('meta[http-equiv="refresh" i]')].map(m => ({ content: m.content, noscript: Boolean(m.closest('noscript')) })),
        links: [...doc.querySelectorAll('main a[href]')]
          .filter(a => a.tabIndex >= 0 && !a.closest('[hidden], [inert], [aria-hidden="true"]'))
          .map(a => ({ text: a.textContent.trim(), href: a.getAttribute('href') })),
      };
    }, await response.text());
    assert.equal(refresh.length, 1, 'Expected one meta refresh');
    assert.ok(refresh[0].noscript, 'The no-JS refresh should not compete with the fragment-preserving script');
    const match = /^\s*0\s*;\s*url\s*=\s*(.+?)\s*$/i.exec(refresh[0].content);
    assert.ok(match, `Expected immediate meta refresh, got ${refresh[0].content}`);
    assert.equal(new URL(match[1], old).href, dest);
    assert.equal(new URL(canonical).pathname, root.pathname, `Wrong canonical for ${old}`);
    const manual = new Set(links.filter(a => a.text).map(a => new URL(a.href, old).href));
    assert.ok(manual.has(dest), `Missing manual default redirect link on ${old}`);
  } finally { await response.dispose(); }
}

async function landed(page, dest, js) {
  await page.waitForURL(dest.href, { waitUntil: 'load' });
  await page.locator(`${dest.hash}:target`).waitFor({ state: 'visible' });
  if (js) {
    // Wait for initialization before leaving the page. The eager map fetch must not be
    // cancelled by this test navigating away before the map is usable.
    const picker = page.locator('#neighborhood-maps').getByRole('combobox', { name: 'Map topic' });
    await picker.waitFor({ state: 'attached' });
    if (dest.hash === '#neighborhood-maps') assert.equal(await picker.inputValue(), dest.searchParams.get('map') || 'rentals');
    if (methodIds.includes(dest.hash.slice(1)) || dest.hash === '#methodology') {
      assert.ok(await page.locator(`details${dest.hash}[open]`).isVisible(), `Sources bookmark still folded at ${dest}`);
    }
  }
  // A fragment jump can bring a lazy map illustration into range *after* load.
  // Let it finish before the test starts the next independent navigation.
  await page.waitForLoadState('networkidle');
}

async function checkOldAddresses(page, root, js, width) {
  for (const [slug, fragment, fragments] of legacyRoutes) {
    const old = new URL(slug, root);
    const dest = new URL(fragment, root);
    const deep = fragments.map(f => Array.isArray(f) ? f : [f, f]);
    if (width === 1280 && !js) await redirectFallback(page, old.href, root, dest.href);
    await page.goto(old.href, { waitUntil: 'commit' });
    await landed(page, dest, js);
    // Check every legacy link in the desktop tour, and the two ambiguous record-checks
    // links at phone size. With scripting off, the static refresh has no incoming hash.
    for (const [from, to] of deep) {
      if (width !== 1280 && from !== '#record-checks') continue;
      await page.goto(new URL(from, old).href, { waitUntil: 'commit' });
      await landed(page, js ? new URL(to, root) : dest, js);
    }
  }
}

async function checkBookmarks(page, root, js) {
  for (const [key, movedTo] of Object.entries({ concentration: '#ownership', mail: '?map=mail#neighborhood-maps',
    squeeze: '?map=pressure#neighborhood-maps', wall: '#transparency' })) {
    const id = `w8-panel-${key}`;
    const dest = new URL(movedTo, root);
    await page.goto('about:blank'); // Exercise a saved bookmark, not a hash change in a previously used map.
    await page.goto(new URL(`#${id}`, root).href);
    // A bridge may resolve immediately with JS. Without JS its named, focusable
    // link must appear at :target, and activating it must reach the same place.
    const bridge = page.locator(`a#${id}:target`);
    if (!js || await bridge.isVisible()) {
      assert.deepEqual(await hrefs(page.locator('a[id^="w8-panel-"]:visible')), [dest.href]);
      assert.ok((await bridge.innerText()).trim());
      if (js) await page.locator('#neighborhood-maps').getByRole('combobox', { name: 'Map topic' }).waitFor();
      await bridge.click();
    }
    await landed(page, dest, js);
  }
}

async function tour(browser, site, width, js, downloads, facts) {
  const context = await browser.newContext({ viewport: { width, height: 800 }, isMobile: width === 360,
    hasTouch: width === 360, javaScriptEnabled: js, serviceWorkers: 'block' });
  context.setDefaultTimeout(8000);
  const errors = await guardNetwork(context, site);
  try {
    const page = await context.newPage();
    const root = new URL(section, site);
    const receipt = new URL('evidence/w8-site.json', root).href;
    const map = { ...facts, requests: 0 };
    page.on('request', r => { if (r.url() === receipt) map.requests++; });
    await page.goto(new URL('explorations/', site).href);
    const entry = page.getByRole('link', { name: 'Who owns Philly?', exact: true });
    assert.deepEqual(await hrefs(entry), [root.href]);
    const card = page.getByRole('article').filter({ has: entry });
    assert.ok(await card.getByRole('heading', { name: headline, exact: true }).isVisible());
    const summary = 'Who holds Philadelphia’s property value? Follow the names on the deeds, the lenders on the mortgages and the housing problems residents reported.';
    assert.ok(await card.getByText(summary, { exact: true }).isVisible(), 'Missing revised directory summary');
    assert.doesNotMatch(await card.innerText(), /\d|housing pressure and compliance/i, 'Directory card shows stale copy or unsupported figures');
    await tabTo(page, entry);
    // Open on a typical phone, then keep the original narrow phone tour (including touch and no-JS).
    if (width === 360) await page.setViewportSize({ width: 390, height: 844 });
    await page.keyboard.press('Enter');
    await page.waitForURL(root.href);
    await checkOpening(page);
    if (width === 360) await page.setViewportSize({ width, height: 800 });
    await checkShare(page, site, root);
    assert.equal(await page.locator('details#methodology:not([open])').count(), 1, 'Sources start folded');
    assert.equal(await page.locator('a[id^="w8-panel-"]:visible').count(), 0);
    const detail = page.locator('article[data-reader-story] details#neighborhood-maps');
    assert.ok(await detail.evaluate(d => d.open), 'The public map should already be expanded on arrival');
    if (js) await detail.getByRole('combobox', { name: 'Map topic' }).waitFor();
    assert.equal(map.requests, js ? 1 : 0, 'Map loads on arrival without a click, unless scripts are disabled');
    await checkNavigation(page, root, site);
    await checkStory(page, root, downloads, map.data, width);
    await noOverflow(page, width);
    await checkTrust(page);
    await checkMap(page, detail, map, js, width);
    await page.keyboard.press('Space');
    assert.equal(await detail.evaluate(d => d.open), false, 'Space should close the map');
    await page.keyboard.press('Enter');
    assert.ok(await detail.evaluate(d => d.open), 'Enter should reopen the map');
    if (js) assert.equal(await detail.getByRole('combobox', { name: 'Map topic' }).inputValue(), 'filings');
    await checkMethods(page, root, width);
    await collectDownloads(page, site, downloads);
    await page.waitForLoadState('networkidle');
    assert.equal(map.requests, js ? 1 : 0, 'One map fetch per story, none with scripts disabled');
    await checkOldAddresses(page, root, js, width);
    await checkBookmarks(page, root, js);
    assert.deepEqual(errors, [], 'Page or network errors');
  } catch (e) {
    throw new Error(`${site.href} at ${width}px with JS ${js ? 'on' : 'off'}${errors.length ? `\n${errors.join('\n')}` : ''}`, { cause: e });
  } finally { await context.close(); }
}

async function main() {
  const bases = process.argv.slice(2);
  const sites = (bases.length ? bases : ['http://127.0.0.1:4321/']).map(loopback);
  const digests = await archiveDigests();
  const facts = await mapFacts(digests);
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE || process.env.CHROME_PATH });
  try {
    for (const site of sites) {
      const downloads = new Map();
      for (const width of [1280, 360]) for (const js of [true, false]) await tour(browser, site, width, js, downloads, facts);
      const root = new URL(section, site);
      for (const suffix of ['records/review-mortgages.json', 'sources/REVIEW_MORTGAGES.md']) {
        const alias = new URL(`capital-pipelines/${suffix}`, root).href;
        assert.ok(downloads.has(new URL(`money-in-motion/${suffix}`, root).href), `Missing canonical link for ${suffix}`);
        assert.ok(!downloads.has(alias), `Link the canonical URL, not ${alias}`);
        downloads.set(alias, path.posix.basename(suffix)); // Still serve the old address, byte for byte.
      }
      const context = await browser.newContext();
      try { await checkDownloads(context.request, downloads, digests); } finally { await context.close(); }
      console.log(`${site.href}: opening takeaways, four chapters, charts, maps, sources, keyboard and bookmarks on desktop and phone with/without JS; ${downloads.size} downloads match archived bytes.`);
    }
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });

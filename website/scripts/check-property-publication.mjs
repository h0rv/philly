// Check the artifact Pages will upload, not the release flags or working copies.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, realpathSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';

const repo = resolve(import.meta.dirname, '../..');
const section = 'explorations/who-owns-philly/';
const gallery = join(repo, 'website/dist/explorations');
const feature = join(gallery, 'who-owns-philly');
const base = process.env.GITHUB_ACTIONS === 'true' && !process.env.SITE_URL
  ? `/${process.env.GITHUB_REPOSITORY?.split('/')[1] ?? 'philly'}/` : '/';
const owner = process.env.GITHUB_REPOSITORY_OWNER ?? process.env.GITHUB_REPOSITORY?.split('/')[0];
const storyURL = new URL(base + section, process.env.SITE_URL || (base !== '/' && owner ? `https://${owner}.github.io` : 'https://philly.horv.co'));
const galleryURL = new URL('../', storyURL);
const aliases = { 'money-in-motion': 'buyers', residents: 'residents', transparency: 'transparency', methodology: 'methodology', 'capital-pipelines': 'financing' };

// Independent inventory of the files readers can download. Never scan the research checkout.
const files = new Map();
function add(prefix, names, source = 'publication/') {
  for (const name of names.split(' ')) files.set(prefix + name, source + name);
}
const money = 'money-in-motion/', capital = 'capital-pipelines/';
add('evidence/', 'w8-site.json');
add('methodology/figures/', 'money-tracts.svg money-platforms.svg', 'docs/');
add(money + 'tables/', 'motion-purchases-annual.csv motion-comparison.json motion-lenders.json motion-origins.csv motion-origins-platform-tracts.csv motion-tracts.csv motion-flips.json');
add(money, 'MONEY_IN_MOTION_REPLAY.md RECORD_CHECKS_REPLAY.md');
add(money + 'sources/', 'MOTION_PURCHASES.md MOTION_LENDERS.md MOTION_ORIGINS.md MOTION_TRACTS.md MOTION_FLIPS.md MOTION_COMPARISON.md REVIEW_RESALES.md REVIEW_MORTGAGES.md');
add(money + 'records/', 'review-resales.json review-mortgages.json');
add(capital, 'CORPORATE_UMBRELLAS_REPLAY.md');
for (const topic of ['loans', 'assignments', 'licenses', 'footprint']) {
  add(capital + 'records/', `umbrella-${topic}.json`);
  add(capital + 'sources/', `UMBRELLA_${topic.toUpperCase()}.md`);
}
files.set(capital + 'sources/UMBRELLA_GOVERNORS.md', 'publication/governors.md');
files.set(capital + 'records/umbrella-governors.json', 'publication/governors.json');
// These two old URLs must still download, even though the article links to the originals.
const mortgageAliases = ['sources/REVIEW_MORTGAGES.md', 'records/review-mortgages.json'];
for (const name of mortgageAliases) files.set(capital + name, files.get(money + name));
assert.equal(files.size, 35);

function noSymlinks(path) {
  assert.equal(realpathSync(path), path, `Symlink in publication path: ${path}`);
  return path;
}
const inventory = ['index.html', ...Object.keys(aliases).map(slug => `${slug}/index.html`), ...files.keys()];
const missing = new Set(inventory);
function checkTree(dir, prefix = '') {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const name = prefix + entry.name;
    if (entry.isDirectory() && inventory.some(file => file.startsWith(name + '/'))) {
      checkTree(join(dir, entry.name), name + '/');
    } else {
      assert(entry.isFile() && missing.delete(name), `Unexpected public entry: ${name}`);
    }
  }
}

// These narrow markup checks read Astro's static HTML. Script text cannot satisfy them.
function html(file) {
  const text = readFileSync(noSymlinks(file), 'utf8')
    .replace(/<!--[\s\S]*?-->|<(script|style|template)\b[^>]*>[\s\S]*?<\/\1>/gi, '');
  assert(!/<base\b/i.test(text), `Unexpected URL base: ${file}`);
  return text;
}
const tags = (text, name) => text.match(new RegExp(`<${name}\\b[^>]*>`, 'gi')) ?? [];
function attr(tag, key) {
  const match = tag.match(new RegExp(`\\s${key}\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s>]+))`, 'i'));
  return match?.[1] ?? match?.[2] ?? match?.[3];
}
const links = text => tags(text, 'a').map(tag => attr(tag, 'href')).filter(Boolean);
const mainContent = page => page.match(/<main\b[^>]*>([\s\S]*?)<\/main>/i)?.[1] ?? '';
const page = html(join(feature, 'index.html'));
assert(tags(page, 'link').some(tag => attr(tag, 'rel') === 'canonical' && attr(tag, 'href') === storyURL.href), 'Incorrect production canonical');
const main = mainContent(page);
const article = main.match(/<article\b[^>]*\sdata-reader-story(?=[\s=>])[^>]*>([\s\S]*?)<\/article>/i)?.[1];
assert(article, 'Missing static Who Owns Philly article (fallback or empty page)');
assert(/<h1\b[^>]*>\s*Who owns Philly\?\s*<\/h1>/i.test(article), 'Missing static headline');
assert(/<ul\b[^>]*\sdata-takeaways(?=[\s=>])/i.test(article), 'Missing static takeaways');
const chapters = tags(article, 'section').filter(tag => attr(tag, 'data-reader-chapter') !== undefined);
assert.deepEqual(chapters.map(tag => [attr(tag, 'id'), attr(tag, 'data-reader-chapter')]),
  ['ownership', 'buyers', 'residents', 'transparency'].map(id => [id, id]), 'Missing or incorrect reader chapters');
assert(tags(article, 'details').some(tag => attr(tag, 'id') === 'neighborhood-maps') &&
  /<div\b[^>]*\sdata-map-atlas(?=[\s=>])/i.test(article) &&
  tags(article, 'a').some(tag => /\sdata-map-receipt(?=[\s=>])/i.test(tag) &&
    new URL(attr(tag, 'href'), storyURL).href === new URL('evidence/w8-site.json', storyURL).href), 'Missing atlas or static map data link');
assert(links(html(join(gallery, 'index.html'))).some(href => new URL(href, galleryURL).href === storyURL.href), 'Gallery does not link to the story');

checkTree(noSymlinks(feature));
assert(!missing.size, `Missing public files: ${[...missing].join(', ')}`);
const manifest = readFileSync(noSymlinks(join(repo, section, 'publication/manifest.sha256')), 'utf8').trimEnd().split(/\r?\n/);
assert.equal(manifest.length, new Set(files.values()).size, 'Unexpected public manifest entries');
for (const [file, source] of files) {
  const digest = createHash('sha256').update(readFileSync(join(feature, file))).digest('hex');
  assert(manifest.includes(`${digest}  ${source}`), `Wrong bytes or missing publication manifest entry for ${file}`);
}

// The archived atlas also contained title cases and assessed dollars for tiny
// groups. Those are not part of the public atlas, even if its digest changes.
const atlas = JSON.parse(readFileSync(join(feature, 'evidence/w8-site.json'), 'utf8'));
assert.deepEqual(Object.keys(atlas).sort(), ['areas', 'asOf', 'mail', 'publication', 'schemaVersion', 'squeeze']);
for (const tiers of [atlas.mail.city, ...atlas.mail.neighborhoods.map(row => row.tiers)]) {
  for (const cell of Object.values(tiers)) assert.deepEqual(Object.keys(cell).sort(), ['parcelSharePct', 'parcels']);
}

const offered = new Set();
for (const tag of tags(main, '(?:a|img)')) {
  const image = /^<img\b/i.test(tag);
  const href = attr(tag, image ? 'src' : 'href');
  if (!href && !image) continue;
  assert(href, `Missing image URL: ${tag}`);
  assert(!/&(?:#|[a-z]+;)/i.test(href.split('?')[0]), `Unexpected HTML entity in URL path: ${href}`);
  const url = new URL(href, storyURL);
  const download = image || /\sdownload(?:[\s=>])/i.test(tag);
  if (!download) {
    // Allow the breadcrumb, home link, and external publisher citations (including GitHub notes).
    if ([storyURL.pathname, galleryURL.pathname, base].includes(url.pathname) && url.origin === storyURL.origin) continue;
    if (url.origin !== storyURL.origin && /^https:\/\//i.test(href) && (url.pathname.endsWith('/') || !extname(url.pathname) ||
      (url.hostname === 'github.com' && url.pathname.startsWith('/h0rv/philly/blob/') && url.pathname.endsWith('.md')))) continue;
  }
  assert.equal(url.origin, storyURL.origin, `Off-site attachment: ${href}`);
  const name = url.pathname.slice(storyURL.pathname.length);
  assert(url.pathname.startsWith(storyURL.pathname) && files.has(name), `Unexpected study URL: ${href}`);
  if (!image) offered.add(name);
}
for (const name of mortgageAliases) offered.add(capital + name);
for (const name of files.keys()) assert(offered.has(name), `Missing download link: ${name}`);

for (const [slug, id] of Object.entries(aliases)) {
  const page = html(join(feature, slug, 'index.html'));
  const from = new URL(slug + '/', storyURL), target = new URL('#' + id, storyURL).href;
  assert(main.includes(` id="${id}"`), `Missing redirect target #${id}`);
  const refresh = tags(page, 'meta').filter(tag => attr(tag, 'http-equiv')?.toLowerCase() === 'refresh');
  const dest = attr(refresh[0] ?? '', 'content')?.match(/^0\s*;\s*url=(.+)$/i)?.[1];
  assert(refresh.length === 1 && dest && new URL(dest, from).href === target, `Wrong no-JS redirect: ${slug}`);
  assert.deepEqual(links(mainContent(page)).map(href => new URL(href, from).href), [target], `Wrong redirect link: ${slug}`);
}
console.log('Verified Who Owns Philly: gallery, article, atlas, 5 redirects and 35 verified downloads.');

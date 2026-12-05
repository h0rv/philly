import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { publicDir } from 'astro:config/server';
import { verifiedReceipt } from '../../scripts/verify-receipt.mjs';

const root = fileURLToPath(new URL('../../explorations/who-owns-philly/', publicDir));
const manifest = 'evidence/motion-manifest.sha256';
export const report = 'MONEY_IN_MOTION.md';
export const figures = ['money-tracts.svg', 'money-platforms.svg'];
export const notes = ['MONEY_IN_MOTION_REPLAY.md', ...['PURCHASES', 'LENDERS', 'ORIGINS', 'TRACTS', 'FLIPS', 'COMPARISON'].map(topic => `sources/MOTION_${topic}.md`)];
export const tables = [
  ['motion-purchases-annual.csv', 'Annual purchases and recorded mortgages'],
  ['motion-comparison.json', 'Calendar and price comparisons'],
  ['motion-lenders.json', 'Mortgage grantees and documented classifications'],
  ['motion-origins.csv', 'Mailing destinations and assessed value'],
  ['motion-origins-platform-tracts.csv', 'Documented platform interests by tract'],
  ['motion-tracts.csv', 'All 408 census tracts'],
  ['motion-flips.json', 'Short holds and permit matches'],
];
export async function reviewedTable(file) {
  if (!tables.some(([name]) => name === file)) throw Error('Unknown public data file');
  return verifiedReceipt(root, `evidence/${file}`, manifest);
}
const checksManifest = 'evidence/review-manifest.sha256';
export const checksReport = 'MONEY_RECORD_CHECKS.md';
export const checksNotes = ['sources/REVIEW_MORTGAGES.md', 'sources/REVIEW_RESALES.md', 'RECORD_CHECKS_REPLAY.md'];
export const checksData = ['review-mortgages.json', 'review-resales.json'];
export function checksAvailable() { return existsSync(`${root}${checksManifest}`); }
export async function checkedAttachment(name) {
  if (checksNotes.includes(name) || name === checksReport) return verifiedReceipt(root, `docs/${name}`, checksManifest);
  const file = checksData.find(f => `records/${f}` === name);
  if (file) return verifiedReceipt(root, `evidence/${file}`, checksManifest);
  throw Error(`Unknown closing record check: ${name}`);
}
export function available() { return existsSync(`${root}${manifest}`); }
export async function reviewed(name) {
  if (name !== report && !notes.includes(name) && !figures.includes(name)) throw Error(`Unknown report attachment: ${name}`);
  return verifiedReceipt(root, `docs/${name}`, manifest);
}

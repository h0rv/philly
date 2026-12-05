import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { publicDir } from 'astro:config/server';
import { verifiedReceipt } from '../../scripts/verify-receipt.mjs';

const root = fileURLToPath(new URL('../../explorations/who-owns-philly/', publicDir));
const manifest = 'evidence/umbrella-manifest.sha256';
export const report = 'CORPORATE_UMBRELLAS.md';
const studies = [
  ['loans', 'Shared mortgages'], ['assignments', 'Assignments'],
  ['licenses', 'Rental operators'], ['governors', 'Pennsylvania company records'],
];
export const attachments = new Map([
  ...studies.map(([key, label]) => [`sources/UMBRELLA_${key.toUpperCase()}.md`, [`docs/sources/UMBRELLA_${key.toUpperCase()}.md`, `${label}: methods`]]),
  ...studies.map(([key, label]) => [`records/umbrella-${key}.json`, [`evidence/umbrella-${key}.json`, `${label}: results (JSON)`]]),
  ['sources/UMBRELLA_FOOTPRINT.md', ['docs/sources/UMBRELLA_FOOTPRINT.md', 'National lender comparison: methods']],
  ['records/umbrella-footprint.json', ['evidence/umbrella-footprint.json', 'National lender comparison: results (JSON)']],
  ['records/review-mortgages.json', ['evidence/review-mortgages.json', 'Lender classifications and short holds (JSON)']],
  ['sources/REVIEW_MORTGAGES.md', ['docs/sources/REVIEW_MORTGAGES.md', 'Lender classification methods']],
  ['CORPORATE_UMBRELLAS_REPLAY.md', ['docs/CORPORATE_UMBRELLAS_REPLAY.md', 'Replay guide']],
]);
export function available() { return existsSync(`${root}${manifest}`); }
export async function checked(name) {
  const file = name === report ? `docs/${report}` : attachments.get(name)?.[0];
  if (!file) throw Error('Not a reviewed public attachment');
  return verifiedReceipt(root, file, manifest);
}

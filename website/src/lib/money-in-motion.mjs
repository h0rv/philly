import { basename } from 'node:path';
import { publicationFile } from './property-sources.mjs';
export const figures = ['money-tracts.svg', 'money-platforms.svg'];
export const notes = ['MONEY_IN_MOTION_REPLAY.md', ...['PURCHASES', 'LENDERS', 'ORIGINS', 'TRACTS', 'FLIPS', 'COMPARISON'].map(topic => `sources/MOTION_${topic}.md`)];
export const tables = [
  ['motion-purchases-annual.csv', 'Annual purchases and recorded mortgages'],
  ['motion-comparison.json', 'Calendar and price comparisons'],
  ['motion-lenders.json', 'Mortgage grantees and documented classifications'],
  ['motion-origins.csv', 'Property counts by mailing destination'],
  ['motion-origins-platform-tracts.csv', 'Documented platform interests by tract'],
  ['motion-tracts.csv', 'All 408 census tracts'],
  ['motion-flips.json', 'Short holds and permit matches'],
];
export async function reviewedTable(file) {
  if (!tables.some(([name]) => name === file)) throw Error('Unknown public data file');
  return publicationFile(`publication/${file}`);
}
export const checksNotes = ['sources/REVIEW_MORTGAGES.md', 'sources/REVIEW_RESALES.md', 'RECORD_CHECKS_REPLAY.md'];
export const checksData = ['review-mortgages.json', 'review-resales.json'];
export async function checkedAttachment(name) {
  if (checksNotes.includes(name)) return publicationFile(`publication/${basename(name)}`);
  const file = checksData.find(f => `records/${f}` === name);
  if (file) return publicationFile(`publication/${file}`);
  throw Error(`Unknown closing record check: ${name}`);
}
export async function reviewed(name) {
  if (figures.includes(name)) return publicationFile(`docs/${name}`);
  if (notes.includes(name)) return publicationFile(`publication/${basename(name)}`);
  throw Error(`Unknown report attachment: ${name}`);
}

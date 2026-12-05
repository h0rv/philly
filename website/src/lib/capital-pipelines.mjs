import { publicationFile } from './property-sources.mjs';
const studies = [
  ['loans', 'Shared mortgages'], ['assignments', 'Assignments'],
  ['licenses', 'Rental operators'],
];
export const attachments = new Map([
  ...studies.map(([key, label]) => [`sources/UMBRELLA_${key.toUpperCase()}.md`, [`publication/UMBRELLA_${key.toUpperCase()}.md`, `${label}: methods`]]),
  ...studies.map(([key, label]) => [`records/umbrella-${key}.json`, [`publication/umbrella-${key}.json`, `${label}: results (JSON)`]]),
  ['sources/UMBRELLA_GOVERNORS.md', ['publication/governors.md', 'Pennsylvania company records: public methods summary']],
  ['records/umbrella-governors.json', ['publication/governors.json', 'Pennsylvania company records: public totals (JSON)']],
  ['sources/UMBRELLA_FOOTPRINT.md', ['publication/UMBRELLA_FOOTPRINT.md', 'National lender comparison: methods']],
  ['records/umbrella-footprint.json', ['publication/umbrella-footprint.json', 'National lender comparison: results (JSON)']],
  ['records/review-mortgages.json', ['publication/review-mortgages.json', 'Lender classifications and short holds (JSON)']],
  ['sources/REVIEW_MORTGAGES.md', ['publication/REVIEW_MORTGAGES.md', 'Lender classification methods']],
  ['CORPORATE_UMBRELLAS_REPLAY.md', ['publication/CORPORATE_UMBRELLAS_REPLAY.md', 'Replay guide']],
]);
export async function checked(name) {
  const file = attachments.get(name)?.[0];
  if (!file) throw Error('Not a reviewed public attachment');
  return publicationFile(file);
}

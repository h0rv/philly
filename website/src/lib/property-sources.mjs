import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { publicDir } from 'astro:config/server';
import { verifiedReceipt } from '../../scripts/verify-receipt.mjs';

const research = fileURLToPath(new URL('../../explorations/who-owns-philly/', publicDir));
const manifest = group => `evidence/${group}-manifest.sha256`;
// Read on demand. Ordinary site pages don't depend on private research files.
const sources = {
  wave8: ['w8-site.json', 'w8-geography-extended.json', 'w8-sectors.json'],
  wave7: ['w7-holdout.json', 'w7-funnel.json', 'w7-funnel-rates.csv', 'w7-closure-comparisons.tsv', 'w7-cases.json'],
  wave6: ['w6-land.json', 'w6-homestead.json.gz'],
  motion: ['motion-comparison.json', 'motion-flips.json', 'motion-tracts.json', 'motion-lenders.json'],
  review: ['review-mortgages.json', 'review-resales.json'],
  umbrella: ['umbrella-assignments.json', 'umbrella-governors.json', 'umbrella-licenses.json'],
};
let ready;
export function readerReady() {
  return ready ??= (async () => {
    if (!Object.keys(sources).every(group => existsSync(path.join(research, manifest(group))))) return false;
    await Promise.all(Object.entries(sources).flatMap(([group, files]) => files.map(file =>
      verifiedReceipt(research, `evidence/${file}`, manifest(group)))));
    return true;
  })();
}

// Keep the original names inside the appendix. Do not copy data/out or expose
// the working directory on the web. ZIPs can be checked in their original place.
const releases = [
  ['draft', 'Address counts and title records'], ['extend', 'Tax and licensing records'],
  ['reopen', 'Assessed value and private holdings'], ['wave5', 'Public land and financing'],
  ['wave6', 'Public sales and rental licenses'], ['wave7', 'Complaints and inspections'],
  ['wave8', 'Housing, mail and neighborhoods'], ['motion', 'Purchases and resales'],
  ['umbrella', 'Company and lender connections'], ['review', 'Mortgage and resale follow-up'],
];
export async function releaseList() {
  return Promise.all(releases.map(async ([key,label]) => {
    const text = await readFile(path.join(research, `evidence/${key}-bundle.sha256`), 'utf8');
    const match = /^([a-f0-9]{64})  (data\/out\/drafts\/[\w-]+\/[\w-]+\.zip)\n$/.exec(text);
    if (!match) throw Error(`Invalid archive seal for ${label}`);
    return { label, digest: match[1], file: match[2] };
  }));
}

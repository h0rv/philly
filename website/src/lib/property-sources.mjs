import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { publicDir } from 'astro:config/server';
import { verifiedReceipt } from '../../scripts/verify-receipt.mjs';

const research = fileURLToPath(new URL('../../explorations/who-owns-philly/', publicDir));

export function publicationFile(source) {
  return verifiedReceipt(research, source, 'publication/manifest.sha256');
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

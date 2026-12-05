import { createHash } from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';

// Verify exactly the bytes that the caller writes; don't reopen the data after hashing.
export async function verifiedReceipt(root, file, manifest) {
  for (const name of [file, manifest]) {
    if (!(await fs.lstat(path.join(root, name))).isFile()) throw Error(`Not a regular file: ${name}`);
  }
  const body = await fs.readFile(path.join(root, file));
  const lines = (await fs.readFile(path.join(root, manifest), 'utf8')).split(/\r?\n/);
  const entries = lines.filter(line => line.endsWith(`  ${file}`));
  const digest = createHash('sha256').update(body).digest('hex');
  if (entries.length !== 1 || entries[0] !== `${digest}  ${file}`) {
    throw Error(`Checksum mismatch or missing/duplicate ${file} in ${manifest}`);
  }
  return body;
}

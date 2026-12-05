import type { APIRoute } from 'astro';
import { reviewedTable, tables } from '../../../../../lib/money-in-motion.mjs';

export function getStaticPaths() {
  return tables.map(([file]) => ({params: {file}}));
}

export const GET: APIRoute = async ({ params }) => {
  const body = await reviewedTable(params.file);
  const type = params.file?.endsWith('.csv') ? 'text/csv' : 'application/json';
  return new Response(new Uint8Array(body), {headers: {'Content-Type': `${type}; charset=utf-8`}});
};

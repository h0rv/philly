import type { APIRoute } from 'astro';
import { attachments, available, checked } from '../../../../lib/capital-pipelines.mjs';

export function getStaticPaths() {
  return available() ? [...attachments.keys()].map(file => ({ params: { file } })) : [];
}

export const GET: APIRoute = async ({ params }) => {
  const name = params.file ?? '';
  const body = await checked(name);
  const type = name.endsWith('.json') ? 'application/json' : 'text/plain';
  return new Response(new Uint8Array(body), { headers: { 'Content-Type': `${type}; charset=utf-8` } });
};

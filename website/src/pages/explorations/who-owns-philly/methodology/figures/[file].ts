import type { APIRoute } from 'astro';
import { available, figures, reviewed } from '../../../../../lib/money-in-motion.mjs';

export function getStaticPaths() {
  return available() ? figures.map((file: string) => ({ params: { file } })) : [];
}

export const GET: APIRoute = async ({ params }) => {
  const body = await reviewed(params.file ?? '');
  return new Response(new Uint8Array(body), { headers: { 'Content-Type': 'image/svg+xml' } });
};

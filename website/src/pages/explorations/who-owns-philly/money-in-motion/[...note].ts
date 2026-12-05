import type { APIRoute } from 'astro';
import { available, checkedAttachment, checksAvailable, checksData, checksNotes, notes, reviewed } from '../../../../lib/money-in-motion.mjs';

export function getStaticPaths() {
  if (!available()) return [];
  const extra = checksAvailable() ? [...checksNotes, ...checksData.map(file => `records/${file}`)] : [];
  return [...notes, ...extra].map((note: string) => ({params: {note}}));
}

export const GET: APIRoute = async ({ params }) => {
  const name = params.note ?? '';
  const bytes = notes.includes(name) ? await reviewed(name) : await checkedAttachment(name);
  const type = name.endsWith('.json') ? 'application/json' : 'text/plain';
  return new Response(new Uint8Array(bytes), {headers: {'Content-Type': `${type}; charset=utf-8`}});
};

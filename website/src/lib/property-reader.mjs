// Historical URLs serve their original attachments. Their former chapter pages
// point to landmarks within the one public feature, relative to either site base.
export const studyPath = `${import.meta.env.BASE_URL}explorations/who-owns-philly/`;
export const readerTitle = 'Who owns Philly? | A Philadelphia property investigation';
export const readerDescription = 'A visual guide to who holds Philadelphia property, who buys it and what the public records can tell residents.';
export const locations = [
  { slug: '', id: 'ownership', label: 'Ownership' },
  { slug: 'money-in-motion/', id: 'buyers', label: 'Buyers and lenders' },
  { id: 'neighborhood-maps', label: 'Maps' },
  { slug: 'residents/', id: 'residents', label: 'What tenants face' },
  { slug: 'transparency/', id: 'transparency', label: 'Company records' },
  { slug: 'methodology/', id: 'methodology', label: 'Sources' },
];
export function readerRoute(path) {
  if (!path.startsWith(studyPath)) return;
  const slug = path.slice(studyPath.length);
  if (slug === 'capital-pipelines/') return { slug, id: 'financing', label: 'Company and lender connections' };
  return locations.find(entry => entry.slug === slug);
}

// Saves text as a file on the person's computer: a Blob behind a temporary object URL.
export function downloadText(filename: string, text: string, type = 'text/plain'): void {
  save(filename, new Blob([text], { type: `${type};charset=utf-8` }));
}
export function downloadBytes(filename: string, bytes: Uint8Array, type: string): void {
  save(filename, new Blob([bytes as BlobPart], { type }));
}

function save(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Revoke later: some browsers start reading the URL only after click() returns.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

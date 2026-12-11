// Registers the service worker that keeps the page usable without a connection, and tells it
// which of this site's files to store. Skipped in development, where files change under it.
export function keepForOffline(): void {
  if (!import.meta.env.PROD || !('serviceWorker' in navigator)) return;
  window.addEventListener('load', () => {
    navigator.serviceWorker
      .register('./sw.js')
      .then(() => navigator.serviceWorker.ready)
      .then(async (reg) => {
        // The build lists this site's files; the worker stores them while the connection is there.
        if (!navigator.onLine) return; // nothing to fetch now; the stored files are already in use
        const res = await fetch('./offline.json');
        if (!res.ok) return;
        const urls = (await res.json()) as string[];
        reg.active?.postMessage({ type: 'keep', urls: urls.map((u) => new URL(u, location.href).href) });
      })
      .catch(() => undefined); // no service worker: the page still works online
  });
}

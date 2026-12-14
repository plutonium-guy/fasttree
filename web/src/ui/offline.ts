// Registers the service worker that keeps the page usable without a connection, and tells it
// which of this site's files to store. Skipped in development, where files change under it.
// The worker also makes the page cross-origin isolated, which lets training use threads; that only
// holds for a page it served, so a first visit is loaded again at once, before anything is done on it.

/** Set for the rest of the tab's life once the page has been loaded again for threads. */
const RELOADED = 'fasttree-isolated-reload';

export function keepForOffline(): void {
  if (!import.meta.env.PROD || !('serviceWorker' in navigator)) return;
  // Anything the person does first rules out the reload: it would lose what they did. A file being
  // dragged in counts from the moment it enters: a reload under it would let the browser open the file.
  let touched = false;
  const touch = () => { touched = true; };
  for (const kind of ['pointerdown', 'keydown', 'dragenter', 'drop'] as const) window.addEventListener(kind, touch, { once: true, capture: true });
  window.addEventListener('load', () => {
    navigator.serviceWorker
      .register('./sw.js')
      .then(() => navigator.serviceWorker.ready)
      .then(async (reg) => {
        if (!window.crossOriginIsolated && !touched && !sessionStorage.getItem(RELOADED)) {
          sessionStorage.setItem(RELOADED, '1');
          // The worker controls the page once it is active; a page it did not serve stays as it was.
          if (navigator.serviceWorker.controller) location.reload();
          else navigator.serviceWorker.addEventListener('controllerchange', () => { if (!touched) location.reload(); }, { once: true });
          return;
        }
        // The build lists this site's files; the worker stores them while the connection is there.
        if (!navigator.onLine) return; // nothing to fetch now; the stored files are already in use
        const res = await fetch('./offline.json');
        if (!res.ok) return;
        // The threaded engine is only of use on a cross-origin-isolated page.
        const urls = ((await res.json()) as string[]).filter((u) => window.crossOriginIsolated || !/fasttree-mt/.test(u));
        reg.active?.postMessage({ type: 'keep', urls: urls.map((u) => new URL(u, location.href).href) });
      })
      .catch(() => undefined); // no service worker: the page still works online
  });
}

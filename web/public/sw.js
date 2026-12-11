// Keeps the page working without a connection. Everything it stores comes from this site.
// Files with a content hash in their name never change, so the stored copy is used first;
// the page itself is fetched fresh when a connection is there.
const CACHE = 'fasttree-v1';
// The stored copy answers whatever headers the request carries.
const MATCH = { ignoreVary: true, ignoreSearch: false };

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((names) => Promise.all(names.filter((n) => n !== CACHE).map((n) => caches.delete(n))))
      .then(() => self.clients.claim()),
  );
});

async function store(request, response) {
  if (response.ok && response.status === 200) {
    const cache = await caches.open(CACHE);
    await cache.put(request, response.clone()).catch(() => undefined);
  }
  return response;
}

self.addEventListener('fetch', (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== 'GET' || url.origin !== self.location.origin) return;
  const hashed = url.pathname.includes('/assets/');
  if (hashed) {
    event.respondWith(caches.match(request, MATCH).then((hit) => hit ?? fetch(request).then((r) => store(request, r))));
    return;
  }
  event.respondWith(
    fetch(request)
      .then((r) => store(request, r))
      .catch(() =>
        caches.match(request, MATCH).then((hit) => {
          if (hit) return hit;
          // Only a page load falls back to the stored page; a missing file stays missing.
          if (request.mode !== 'navigate') return Response.error();
          return caches.match('./index.html', MATCH).then((page) => page ?? Response.error());
        }),
      ),
  );
});

// The page lists the files it needs once it has loaded, so they are stored before the connection goes.
self.addEventListener('message', (event) => {
  const urls = event.data && event.data.type === 'keep' ? event.data.urls : null;
  if (!Array.isArray(urls)) return;
  event.waitUntil(
    caches.open(CACHE).then(async (cache) => {
      // Files of an earlier version of the site are dropped (DuckDB is kept: it is not in the list).
      const wanted = new Set(urls);
      for (const old of await cache.keys()) {
        if (old.url.includes('/assets/') && !/duckdb/i.test(old.url) && !wanted.has(old.url)) await cache.delete(old);
      }
      return Promise.all(
        urls.map((u) =>
          cache.match(u).then((hit) => hit ?? fetch(u).then((r) => (r.ok ? cache.put(u, r) : undefined)).catch(() => undefined)),
        ),
      );
    }),
  );
});

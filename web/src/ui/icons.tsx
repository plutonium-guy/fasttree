// Small line icons, drawn here so the page loads nothing for them. They repeat what the words say.
const PATHS = {
  plus: 'M8 3v10M3 8h10',
  play: 'M5 3.2v9.6L12.5 8z',
  down: 'M8 2.5v7.5M4.8 7 8 10.2 11.2 7M3 13h10',
  table: 'M2.5 3.5h11v9h-11zM2.5 6.5h11M6.5 6.5v6',
  steps: 'M3 4h2M3 8h2M3 12h2M7.5 4H13M7.5 8H13M7.5 12H13',
  model: 'M8 2.5v3.5M8 6 4 9.5M8 6l4 3.5M4 9.5V13M12 9.5V13M2.8 13h2.4M10.8 13h2.4',
  menu: 'M2.5 4h11M2.5 8h11M2.5 12h11',
  undo: 'M6 3.5 3 6.5l3 3M3.2 6.5H10a3.2 3.2 0 0 1 0 6.4H7',
  sun: 'M8 5.2a2.8 2.8 0 1 0 0 5.6 2.8 2.8 0 0 0 0-5.6M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1',
  moon: 'M13 9.6A5.6 5.6 0 0 1 6.4 3 5.6 5.6 0 1 0 13 9.6z',
  check: 'M3.5 8.4 6.6 11.5 12.5 4.8',
  cross: 'M4.5 4.5l7 7M11.5 4.5l-7 7',
  alert: 'M8 3.5v5.6M8 12.2v.3',
  star: 'M8 2.3l1.75 3.6 3.95.55-2.86 2.77.68 3.93L8 11.3l-3.52 1.85.68-3.93L2.3 6.45l3.95-.55z',
} as const;

export function Icon({ name }: { name: keyof typeof PATHS }) {
  return (
    <svg class={`icon icon-${name}`} viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" focusable="false">
      <path d={PATHS[name]} />
    </svg>
  );
}

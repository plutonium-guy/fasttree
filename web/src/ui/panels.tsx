// The side panels' widths and whether the left one is shown: dragged or moved with the arrow keys,
// and remembered in this browser.
import { useCallback, useState } from 'preact/hooks';

export interface Panels { left: number; right: number; shut: boolean }
type Side = 'left' | 'right';
const KEY = 'fasttree-panels';
const START: Panels = { left: 272, right: 380, shut: false };
const LIMITS: Record<Side, [number, number]> = { left: [200, 480], right: [300, 640] };
const clamp = (side: Side, v: number): number => Math.round(Math.min(LIMITS[side][1], Math.max(LIMITS[side][0], v)));

function saved(): Panels {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? 'null') as Partial<Panels> | null;
    if (!v) return START;
    return { left: clamp('left', Number(v.left) || START.left), right: clamp('right', Number(v.right) || START.right), shut: v.shut === true };
  } catch {
    return START;
  }
}

export function usePanels(): [Panels, (change: Partial<Panels>) => void] {
  const [panels, set] = useState(saved);
  const change = useCallback((c: Partial<Panels>) => set((p) => {
    const next = { ...p, ...c };
    try {
      localStorage.setItem(KEY, JSON.stringify(next));
    } catch {
      // Storage may be off; the widths then last as long as the page.
    }
    return next;
  }), []);
  return [panels, change];
}

/** The line between two areas. `side`: the panel whose width it sets. */
export function Handle({ side, panels, change }: { side: Side; panels: Panels; change: (c: Partial<Panels>) => void }) {
  const sign = side === 'left' ? 1 : -1;
  return (
    <div
      class="handle"
      role="separator"
      tabIndex={0}
      aria-orientation="vertical"
      aria-label={side === 'left' ? 'Width of the columns panel' : 'Width of the settings panel'}
      aria-valuenow={panels[side]}
      aria-valuemin={LIMITS[side][0]}
      aria-valuemax={LIMITS[side][1]}
      data-testid={`handle-${side}`}
      title="Drag to resize; double-click for the usual width"
      onDblClick={() => change({ [side]: START[side] })}
      onKeyDown={(e) => {
        const step = e.key === 'ArrowRight' ? 16 : e.key === 'ArrowLeft' ? -16 : 0;
        if (step === 0) return;
        e.preventDefault();
        change({ [side]: clamp(side, panels[side] + sign * step) });
      }}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        const el = e.currentTarget;
        el.setPointerCapture(e.pointerId);
        const [from, width] = [e.clientX, panels[side]];
        const move = (m: PointerEvent) => change({ [side]: clamp(side, width + sign * (m.clientX - from)) });
        const end = () => {
          el.removeEventListener('pointermove', move);
          el.removeEventListener('pointerup', end);
          el.removeEventListener('pointercancel', end);
        };
        el.addEventListener('pointermove', move);
        el.addEventListener('pointerup', end);
        el.addEventListener('pointercancel', end);
      }}
    />
  );
}

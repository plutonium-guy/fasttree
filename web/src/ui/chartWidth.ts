// The width the wide line charts are drawn at. They scale to fit their box, so on a phone a
// 640-wide drawing would shrink its labels to about 6 px; there it is drawn narrower instead.
import { useEffect, useState } from 'preact/hooks';

const NARROW = '(max-width: 520px)';
const narrowNow = (): boolean => typeof matchMedia === 'function' && matchMedia(NARROW).matches;

export function useChartWidth(wide = 640, narrow = 380): number {
  const [isNarrow, setNarrow] = useState(narrowNow);
  useEffect(() => {
    if (typeof matchMedia !== 'function') return;
    const q = matchMedia(NARROW);
    const on = () => setNarrow(q.matches);
    q.addEventListener('change', on);
    return () => q.removeEventListener('change', on);
  }, []);
  return isNarrow ? narrow : wide;
}

// How a cell is shown in a grid: long numbers shortened, with the full value kept for the hover
// and for every download.
const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumSignificantDigits: 4 });
const PLAIN = /^[+-]?\d+(\.\d+)?([eE][+-]?\d+)?$/;

/** `share`: the column holds chances from 0 to 1, shown as percentages. */
export function tidyCell(cell: string, share = false): string {
  const text = cell.trim();
  if (!PLAIN.test(text)) return cell;
  const v = Number(text);
  if (!Number.isFinite(v)) return cell;
  if (share && v >= 0 && v <= 1) {
    if (v > 0 && v < 0.001) return '<0.1%';
    if (v < 1 && v > 0.999) return '>99.9%';
    return `${(v * 100).toFixed(1)}%`;
  }
  const size = Math.abs(v);
  if (size >= 1e7) return compact.format(v);
  if (size > 0 && size < 1e-4) return v.toPrecision(2);
  const decimals = /\.(\d+)$/.exec(text)?.[1]?.length ?? (/[eE]/.test(text) ? 9 : 0);
  if (decimals <= 3) return cell;
  // Enough digits to tell values apart, without the tail.
  const digits = size >= 1000 ? 2 : size >= 1 ? 3 : 4;
  return String(Number(v.toFixed(digits)));
}

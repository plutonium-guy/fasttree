// A model as a small Python project: the model file, a script that prepares new rows the way the
// page does and predicts, and the packages it needs. Nothing about the person's rows is in it
// beyond what the model file itself holds.
import { strToU8, zipSync } from 'fflate';
import { isHoliday } from '../data/holidays';
import { modelFileName, type ModelFile } from './modelFile';
import template from './predict.py.txt?raw';

const DAY = 86_400_000;
const FROM_YEAR = 1990;
const TO_YEAR = 2060;

export function predictScript(m: ModelFile): string {
  const country = m.schema.forecast?.holidays;
  const days: number[] = [];
  if (country) {
    for (let d = Date.UTC(FROM_YEAR, 0, 1) / DAY; d < Date.UTC(TO_YEAR, 0, 1) / DAY; d++) if (isHoliday(country, d)) days.push(d);
  }
  return template.replace('__HOLIDAYS__', `[${days.join(', ')}]`);
}

/** The libraries the model was made with. XGBoost's own build here has no release on PyPI, so any of the same series will do. */
export function requirements(m: ModelFile): string {
  const engines = new Map([[m.engine, m.engineVersion], ...(m.members ? m.members.map((x) => [x.engine, m.engineVersion] as const) : []), ...(m.blend ? [[m.blend.engine, m.blend.engineVersion] as const] : [])]);
  const lines = ['numpy', 'pandas'];
  for (const [engine, version] of engines) {
    const [major, minor] = version.split('.');
    lines.push(`${engine}>=${major}.${minor}.0,<${Number(major) + 1}`);
  }
  return `${lines.join('\n')}\n`;
}

export function pythonProject(m: ModelFile): { name: string; bytes: Uint8Array } {
  const bytes = zipSync({
    'predict.py': strToU8(predictScript(m)),
    'model.fasttree.json': strToU8(JSON.stringify(m)),
    'requirements.txt': strToU8(requirements(m)),
  });
  return { name: modelFileName(m).replace(/\.fasttree\.json$/, '-python.zip'), bytes };
}

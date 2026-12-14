// Just enough of DOMParser for the Excel reader to run under node (the tests have no browser).
class El {
  children: El[] = [];
  text = '';
  parentElement: El | null = null;
  constructor(public localName: string, private attrs: Record<string, string>) {}
  getAttribute(n: string): string | null {
    return this.attrs[n] ?? null;
  }
  getAttributeNS(_ns: string, n: string): string | null {
    return this.attrs[`r:${n}`] ?? this.attrs[n] ?? null;
  }
  get textContent(): string {
    return this.text + this.children.map((c) => c.textContent).join('');
  }
  getElementsByTagNameNS(_ns: string, tag: string): El[] {
    const out: El[] = [];
    const walk = (e: El) => {
      for (const c of e.children) {
        if (tag === '*' || c.localName === tag) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
}

const decode = (s: string) =>
  s
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCodePoint(parseInt(h, 16)))
    .replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(Number(d)))
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, '&');

function parse(xml: string): El {
  const root = new El('#document', {});
  const stack: El[] = [root];
  const re = /<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<\/([\w:.-]+)\s*>|<([\w:.-]+)((?:\s+[\w:.-]+="[^"]*")*)\s*(\/?)>|([^<]+)/g;
  for (let m; (m = re.exec(xml)); ) {
    const top = stack[stack.length - 1]!;
    if (m[1] !== undefined) stack.pop();
    else if (m[2] !== undefined) {
      const attrs: Record<string, string> = {};
      for (const a of m[3]!.matchAll(/([\w:.-]+)="([^"]*)"/g)) attrs[a[1]!] = decode(a[2]!);
      const e = new El(m[2].replace(/^.*:/, ''), attrs);
      e.parentElement = top;
      top.children.push(e);
      if (!m[4]) stack.push(e);
    } else if (m[5] !== undefined) top.text += decode(m[5]);
  }
  return root;
}

export function installDomParser(): void {
  (globalThis as { DOMParser?: unknown }).DOMParser = class {
    parseFromString(s: string) {
      return parse(s);
    }
  };
}

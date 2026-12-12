// Tells the person that training is over when they are looking at another tab: a note from the
// browser, if they asked for one, and the page's title in any case.
const NAME = 'fasttree: train a model in your browser';
let usual: string | null = null;
let wanted = false;

export const canNotify = (): boolean => typeof Notification !== 'undefined' && Notification.permission !== 'denied';

/** Asks the browser for leave; resolves to whether a note will be shown. */
export async function askToNotify(): Promise<boolean> {
  try {
    wanted = (await Notification.requestPermission()) === 'granted';
  } catch {
    wanted = false;
  }
  return wanted;
}

/** Puts something before the page's name in the tab, or takes it away again. */
export function tabSays(text: string | null): void {
  usual ??= document.title || NAME;
  document.title = text === null ? usual : `${text} · fasttree`;
}

export function trainingOver(text: string): void {
  if (!document.hidden) {
    tabSays(null);
    return;
  }
  tabSays('✓ Done');
  const back = () => {
    if (document.hidden) return;
    tabSays(null);
    document.removeEventListener('visibilitychange', back);
  };
  document.addEventListener('visibilitychange', back);
  if (!wanted) return;
  try {
    const note = new Notification('Training is over', { body: text });
    note.onclick = () => {
      window.focus();
      note.close();
    };
  } catch {
    // Some phones only allow notes from a service worker; the title still says it.
  }
}

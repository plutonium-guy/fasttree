// A question before something that cannot simply be ignored.
import { useEffect, useRef } from 'preact/hooks';

export function Ask({ title, text, yes, no, testId, onYes, onNo }: { title: string; text: string; yes: string; no: string; testId: string; onYes: () => void; onNo: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog ref={ref} class="ask" aria-labelledby="ask-title" data-testid={testId} onCancel={(e) => { e.preventDefault(); onNo(); }}>
      <h2 id="ask-title">{title}</h2>
      <p>{text}</p>
      <div class="actions">
        <button type="button" data-testid={`${testId}-no`} onClick={onNo}>{no}</button>
        <button type="button" class="primary" data-testid={`${testId}-yes`} onClick={onYes}>{yes}</button>
      </div>
    </dialog>
  );
}

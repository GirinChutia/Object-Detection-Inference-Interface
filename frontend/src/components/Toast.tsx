import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';

export interface ToastItem {
  id: number;
  kind: 'info' | 'success' | 'error';
  message: string;
}

export function ToastStack({
  items,
  onDismiss,
}: {
  items: ToastItem[];
  onDismiss: (id: number) => void;
}) {
  if (items.length === 0) return null;
  return (
    <div
      className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm pointer-events-none"
      role="status"
      aria-live="polite"
    >
      {items.map((t) => {
        const icon =
          t.kind === 'error' ? (
            <AlertCircle size={15} strokeWidth={1.7} className="text-[var(--danger)] shrink-0" />
          ) : t.kind === 'success' ? (
            <CheckCircle2 size={15} strokeWidth={1.7} className="text-[var(--success)] shrink-0" />
          ) : (
            <Info size={15} strokeWidth={1.7} className="text-[var(--coral)] shrink-0" />
          );
        const borderClass =
          t.kind === 'error'
            ? 'border-[var(--danger)]'
            : t.kind === 'success'
              ? 'border-[var(--success)]'
              : 'border-[var(--border-strong)]';
        return (
          <div
            key={t.id}
            className={`pointer-events-auto flex items-start gap-2.5 px-3 py-2.5 rounded-[6px] border ${borderClass} bg-[var(--bg-popover)] text-[var(--ink)] text-[12.5px]`}
            style={{ boxShadow: 'var(--shadow-popover)' }}
          >
            <div className="mt-0.5">{icon}</div>
            <div className="flex-1 min-w-0 break-words">{t.message}</div>
            <button
              type="button"
              onClick={() => onDismiss(t.id)}
              className="odii-btn-ghost p-0.5 -mr-1 -mt-0.5 shrink-0"
              aria-label="Dismiss notification"
            >
              <X size={13} strokeWidth={1.7} />
            </button>
          </div>
        );
      })}
    </div>
  );
}

import { X } from 'lucide-react';

const SHORTCUTS: Array<{ keys: string[]; label: string }> = [
  { keys: ['⌘/Ctrl', 'Enter'], label: 'Run inference on current image in Inspect' },
  { keys: ['1', '5'], label: 'Switch workspace tab (Inspect to Catalog)' },
  { keys: ['H'], label: 'Hold to hide bounding boxes temporarily' },
  { keys: ['0'], label: 'Fit image to viewport' },
  { keys: ['='], label: 'Zoom to 100% pixel scale' },
  { keys: ['Space'], label: 'Hold and drag to pan in any tool mode' },
  { keys: ['←', '→'], label: 'Previous / next image in uploaded batch' },
  { keys: ['Esc'], label: 'Cancel active drawing or close popover' },
  { keys: ['⌘/Ctrl', 'V'], label: 'Paste image from clipboard into Inspect' },
  { keys: ['?'], label: 'Toggle this shortcuts reference' },
];

export function ShortcutsModal({
  onClose,
  version,
}: {
  onClose: () => void;
  version?: string;
}) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--backdrop)] backdrop-blur-[2px] p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      role="dialog"
      aria-modal="true"
      aria-labelledby="shortcuts-title"
    >
      <div
        className="odii-fade-up w-full max-w-md rounded-[8px] border border-[var(--border-strong)] bg-[var(--bg-popover)] text-[var(--ink)] overflow-hidden"
        style={{ boxShadow: 'var(--shadow-modal)' }}
      >
        <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-subtle)] bg-[var(--bg-chrome)]">
          <h2 id="shortcuts-title" className="text-[14px] font-semibold">
            Keyboard shortcuts
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="odii-btn-ghost p-1"
            aria-label="Close shortcuts"
          >
            <X size={15} strokeWidth={1.7} />
          </button>
        </div>
        <div className="px-4 py-1 divide-y divide-[var(--border-subtle)]">
          {SHORTCUTS.map((item) => (
            <div key={item.label} className="flex items-center justify-between gap-4 py-2 text-[12.5px]">
              <span className="text-[var(--ink-secondary)]">{item.label}</span>
              <span className="flex items-center gap-1 shrink-0">
                {item.keys.map((k, idx) => (
                  <span key={`${k}-${idx}`} className="flex items-center gap-1">
                    {idx > 0 && item.keys[0] === '1' && (
                      <span className="text-[var(--ink-muted)] text-[11px]">to</span>
                    )}
                    <kbd className="font-mono text-[11px] font-medium px-1.5 py-0.5 rounded-[4px] bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-[inset_0_-1px_0_var(--border)] text-[var(--ink)]">
                      {k}
                    </kbd>
                  </span>
                ))}
              </span>
            </div>
          ))}
        </div>
        <div className="px-4 py-2.5 border-t border-[var(--border-subtle)] bg-[var(--bg-chrome)] flex items-center justify-between text-[11px] font-mono text-[var(--ink-muted)]">
          <span>ODII Studio{version ? ` v${version}` : ''}</span>
          <span>Esc to close</span>
        </div>
      </div>
    </div>
  );
}

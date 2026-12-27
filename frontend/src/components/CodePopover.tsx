import { useEffect, useState } from 'react';
import { Check, Copy, X } from 'lucide-react';

export function CodePopover({
  title = 'Reproducible odii code',
  pythonCode,
  cliCode,
  onClose,
}: {
  title?: string;
  pythonCode: string;
  cliCode: string;
  onClose: () => void;
}) {
  const [tab, setTab] = useState<'python' | 'cli'>('python');
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const activeCode = tab === 'python' ? pythonCode : cliCode;

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(activeCode);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Fallback ignored if clipboard blocked
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--backdrop)] backdrop-blur-[2px] p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      role="dialog"
      aria-modal="true"
      aria-labelledby="code-popover-title"
    >
      <div
        className="odii-fade-up w-full max-w-2xl rounded-[8px] border border-[var(--border-strong)] bg-[var(--bg-popover)] text-[var(--ink)] overflow-hidden"
        style={{ boxShadow: 'var(--shadow-modal)' }}
      >
        <div className="flex items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border-subtle)] bg-[var(--bg-chrome)]">
          <h2 id="code-popover-title" className="text-[14px] font-semibold truncate">
            {title}
          </h2>
          <div className="flex items-center gap-2 shrink-0">
            <div className="flex items-center p-0.5 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border)]">
              <button
                type="button"
                onClick={() => setTab('python')}
                className={`px-2.5 h-6 rounded-[4px] text-[11.5px] font-medium transition-colors ${
                  tab === 'python'
                    ? 'bg-[var(--bg-elevated)] text-[var(--ink)]'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                Python API
              </button>
              <button
                type="button"
                onClick={() => setTab('cli')}
                className={`px-2.5 h-6 rounded-[4px] text-[11.5px] font-medium transition-colors ${
                  tab === 'cli'
                    ? 'bg-[var(--bg-elevated)] text-[var(--ink)]'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                CLI
              </button>
            </div>
            <button
              type="button"
              onClick={handleCopy}
              className="odii-btn-secondary flex items-center gap-1.5 px-2.5 h-7 text-[11.5px]"
            >
              {copied ? (
                <>
                  <Check size={13} strokeWidth={1.7} className="text-[var(--success)]" />
                  Copied
                </>
              ) : (
                <>
                  <Copy size={13} strokeWidth={1.7} />
                  Copy
                </>
              )}
            </button>
            <button
              type="button"
              onClick={onClose}
              className="odii-btn-ghost p-1"
              aria-label="Close code dialog"
            >
              <X size={15} strokeWidth={1.7} />
            </button>
          </div>
        </div>

        <div className="p-3 bg-[var(--bg-popover)]">
          <pre className="m-0 p-4 max-h-[60vh] overflow-auto bg-[var(--bg-well)] border border-[var(--border-subtle)] rounded-[6px] text-[12px] leading-relaxed font-mono text-[var(--ink)] whitespace-pre-wrap [overflow-wrap:anywhere]">
            {activeCode}
          </pre>
        </div>
      </div>
    </div>
  );
}

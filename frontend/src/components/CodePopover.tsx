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
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      role="dialog"
      aria-modal="true"
      aria-labelledby="code-popover-title"
    >
      <div
        className="w-full max-w-2xl rounded-[6px] border border-[var(--border)] bg-[var(--bg-popover)] text-[var(--ink)] overflow-hidden"
        style={{ boxShadow: 'var(--shadow-modal)' }}
      >
        <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-subtle)]">
          <h2 id="code-popover-title" className="text-[14px] font-semibold">
            {title}
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="odii-btn-ghost p-1"
            aria-label="Close code dialog"
          >
            <X size={15} strokeWidth={1.7} />
          </button>
        </div>

        <div className="flex items-center justify-between px-4 py-2 border-b border-[var(--border-subtle)] bg-[var(--bg-chrome)]">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setTab('python')}
              className={`px-2.5 py-1 rounded-[4px] text-[12px] font-medium transition-colors ${
                tab === 'python'
                  ? 'bg-[var(--bg-elevated)] text-[var(--ink)] border border-[var(--border)]'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)] border border-transparent'
              }`}
            >
              Python API
            </button>
            <button
              type="button"
              onClick={() => setTab('cli')}
              className={`px-2.5 py-1 rounded-[4px] text-[12px] font-medium transition-colors ${
                tab === 'cli'
                  ? 'bg-[var(--bg-elevated)] text-[var(--ink)] border border-[var(--border)]'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink)] border border-transparent'
              }`}
            >
              CLI
            </button>
          </div>
          <button
            type="button"
            onClick={handleCopy}
            className="odii-btn-secondary flex items-center gap-1.5 px-2.5 py-1 text-[12px]"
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
        </div>

        <pre className="m-0 p-4 overflow-x-auto bg-[var(--bg-well)] text-[12px] leading-relaxed font-mono text-[var(--ink)] whitespace-pre">
          {activeCode}
        </pre>
      </div>
    </div>
  );
}

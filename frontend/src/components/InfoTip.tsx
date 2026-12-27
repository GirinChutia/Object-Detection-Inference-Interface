import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Info } from 'lucide-react';

interface InfoTipProps {
  text: string;
  label?: string;
}

const TOOLTIP_MAX_W = 260;
const VIEWPORT_MARGIN = 10;
const GAP = 6;

export function InfoTip({ text, label = 'More information' }: InfoTipProps) {
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const tipRef = useRef<HTMLDivElement | null>(null);
  const tipId = useId();
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number; ready: boolean }>({
    top: -9999,
    left: -9999,
    ready: false,
  });

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    const tip = tipRef.current;
    if (!trigger || !tip) return;
    const tr = trigger.getBoundingClientRect();
    const tipRect = tip.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    // Prefer above trigger; flip below when not enough headroom.
    let top = tr.top - tipRect.height - GAP;
    if (top < VIEWPORT_MARGIN) {
      top = Math.min(vh - tipRect.height - VIEWPORT_MARGIN, tr.bottom + GAP);
    }

    // Center horizontally over trigger and clamp within viewport bounds.
    let left = tr.left + tr.width / 2 - tipRect.width / 2;
    left = Math.max(VIEWPORT_MARGIN, Math.min(vw - tipRect.width - VIEWPORT_MARGIN, left));

    setPos({ top: Math.round(top), left: Math.round(left), ready: true });
  }, []);

  useLayoutEffect(() => {
    if (!open) {
      setPos((p) => (p.ready ? { ...p, ready: false } : p));
      return;
    }
    updatePosition();
  }, [open, text, updatePosition]);

  useEffect(() => {
    if (!open) return;
    const onScrollOrResize = () => updatePosition();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('scroll', onScrollOrResize, true);
    window.addEventListener('resize', onScrollOrResize);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('scroll', onScrollOrResize, true);
      window.removeEventListener('resize', onScrollOrResize);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [open, updatePosition]);

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        aria-label={label}
        aria-describedby={open ? tipId : undefined}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={(e) => {
          // Stop accordion headers from toggling when clicking the info icon.
          e.stopPropagation();
        }}
        className="inline-flex items-center justify-center rounded-[3px] text-[var(--ink-muted)] opacity-55 hover:opacity-100 hover:text-[var(--ink)] focus-visible:opacity-100 focus-visible:text-[var(--ink)] transition-all shrink-0 cursor-help"
      >
        <Info size={12.5} strokeWidth={1.7} />
      </button>

      {open &&
        createPortal(
          <div
            ref={tipRef}
            id={tipId}
            role="tooltip"
            style={{
              position: 'fixed',
              top: pos.top,
              left: pos.left,
              maxWidth: TOOLTIP_MAX_W,
              boxShadow: 'var(--shadow-popover)',
              opacity: pos.ready ? 1 : 0,
            }}
            className="z-[80] pointer-events-none px-3 py-2 rounded-[6px] border border-[var(--border)] bg-[var(--bg-popover)] text-[var(--ink-secondary)] text-[11.5px] leading-relaxed font-normal transition-opacity duration-150"
          >
            {text}
          </div>,
          document.body,
        )}
    </>
  );
}

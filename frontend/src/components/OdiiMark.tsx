export function OdiiMark({ className = 'w-5 h-5' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <path
        d="M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4"
        stroke="var(--accent)"
        strokeWidth="2"
        strokeLinecap="square"
        strokeLinejoin="miter"
      />
      <rect x="7" y="7" width="10" height="10" stroke="currentColor" strokeWidth="1.7" />
      <rect x="7" y="4" width="6" height="3" fill="var(--accent)" />
    </svg>
  );
}

import { ChevronDown, HelpCircle, Moon, Sun } from 'lucide-react';
import { OdiiMark, OdiiWordmark } from './OdiiMark';
import type { LoadedModel, Theme, WorkspaceId } from '../types';

const TABS: Array<{ id: WorkspaceId; label: string; keyHint: string }> = [
  { id: 'inspect', label: 'Inspect', keyHint: '1' },
  { id: 'compare', label: 'Compare', keyHint: '2' },
  { id: 'track', label: 'Track', keyHint: '3' },
  { id: 'bench', label: 'Bench & Export', keyHint: '4' },
  { id: 'catalog', label: 'Catalog', keyHint: '5' },
];

interface TopBarProps {
  version: string;
  activeTab: WorkspaceId;
  onSelectTab: (tab: WorkspaceId) => void;
  activeModel: LoadedModel | null;
  loadedCount: number;
  onOpenModelManager: () => void;
  theme: Theme;
  onToggleTheme: () => void;
  onOpenShortcuts: () => void;
}

export function TopBar({
  version,
  activeTab,
  onSelectTab,
  activeModel,
  loadedCount,
  onOpenModelManager,
  theme,
  onToggleTheme,
  onOpenShortcuts,
}: TopBarProps) {
  return (
    <header className="h-12 max-md:h-auto max-md:flex-wrap max-md:pt-2 shrink-0 flex items-center justify-between gap-3 px-4 bg-[var(--bg-chrome)] border-b border-[var(--border)]">
      {/* Left: Flagship brand lockup */}
      <div
        className="flex items-center gap-2 shrink-0 min-w-0"
        title={version ? `ODII Studio v${version}` : 'ODII Studio'}
      >
        <OdiiMark className="w-[22px] h-[22px] shrink-0" />
        <div className="flex items-baseline gap-2 leading-none">
          <OdiiWordmark className="h-[13px] w-[38px] shrink-0 text-[var(--ink)]" />
          <span className="hidden sm:inline font-medium text-[13.5px] tracking-[-0.01em] text-[var(--ink-muted)]">
            Studio
          </span>
        </div>
      </div>

      {/* Center: 5 Workspace tabs */}
      <nav
        className="flex items-stretch h-full max-md:order-last max-md:w-full max-md:h-10 overflow-x-auto no-scrollbar"
        aria-label="Workspaces"
      >
        {TABS.map((tab) => {
          const active = tab.id === activeTab;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onSelectTab(tab.id)}
              title={`${tab.label} (${tab.keyHint})`}
              className={`relative px-1 h-full flex items-center whitespace-nowrap transition-colors ${
                active
                  ? 'text-[var(--ink)] font-semibold'
                  : 'text-[var(--ink-muted)] font-medium hover:text-[var(--ink)]'
              }`}
              aria-current={active ? 'page' : undefined}
            >
              <span
                className={`h-8 px-3 flex items-center rounded-[6px] text-[13px] transition-colors ${
                  active ? '' : 'hover:bg-[var(--bg-hover)]/60'
                }`}
              >
                {tab.label}
              </span>
              {active && (
                <span className="absolute inset-x-3 bottom-0 h-[2px] bg-[var(--accent)]" />
              )}
            </button>
          );
        })}
      </nav>

      {/* Right: Model switcher, theme toggle, shortcuts */}
      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={onOpenModelManager}
          className="flex items-center gap-2 px-2.5 h-8 rounded-[6px] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] border border-[var(--border)] hover:border-[var(--border-strong)] text-[12px] transition-colors max-w-[288px]"
          title={
            loadedCount > 0
              ? `Manage & load models (${loadedCount} loaded)`
              : 'Open model manager'
          }
        >
          <span
            className={`w-[6px] h-[6px] rounded-full shrink-0 ${
              activeModel ? 'bg-[var(--success)]' : 'bg-[var(--border-control)]'
            }`}
          />
          {activeModel ? (
            <span className="flex items-center gap-1.5 min-w-0">
              <span className="font-mono font-medium truncate text-[var(--ink)]">
                {activeModel.label}
              </span>
              <span className="hidden md:inline font-mono text-[11px] text-[var(--ink-muted)] shrink-0">
                {activeModel.device}
              </span>
              {loadedCount > 1 && (
                <span className="font-mono text-[10.5px] px-1 rounded-[3px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[var(--ink-secondary)] tabular-nums shrink-0 leading-[1.2]">
                  {loadedCount} loaded
                </span>
              )}
            </span>
          ) : (
            <span className="text-[var(--ink-secondary)] truncate">Load model</span>
          )}
          <ChevronDown size={13} strokeWidth={1.7} className="text-[var(--ink-muted)] shrink-0" />
        </button>

        <span className="h-4 w-px bg-[var(--border-subtle)] mx-0.5 shrink-0" aria-hidden="true" />

        <button
          type="button"
          onClick={onToggleTheme}
          className="odii-btn-ghost w-8 h-8 flex items-center justify-center"
          title={theme === 'darkroom' ? 'Switch to Paper light theme' : 'Switch to Darkroom theme'}
          aria-label={theme === 'darkroom' ? 'Switch to Paper light theme' : 'Switch to Darkroom theme'}
        >
          {theme === 'darkroom' ? (
            <Sun size={15} strokeWidth={1.7} />
          ) : (
            <Moon size={15} strokeWidth={1.7} />
          )}
        </button>

        <button
          type="button"
          onClick={onOpenShortcuts}
          className="odii-btn-ghost w-8 h-8 flex items-center justify-center"
          title="Keyboard shortcuts (?)"
          aria-label="Keyboard shortcuts"
        >
          <HelpCircle size={15} strokeWidth={1.7} />
        </button>
      </div>
    </header>
  );
}

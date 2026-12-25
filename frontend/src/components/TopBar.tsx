import { ChevronDown, HelpCircle, Moon, Sun } from 'lucide-react';
import { OdiiMark } from './OdiiMark';
import type { LoadedModel, Theme, WorkspaceId } from '../types';

const TABS: Array<{ id: WorkspaceId; label: string }> = [
  { id: 'inspect', label: 'Inspect' },
  { id: 'compare', label: 'Compare' },
  { id: 'track', label: 'Track' },
  { id: 'bench', label: 'Bench & Export' },
  { id: 'catalog', label: 'Catalog' },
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
    <header className="h-12 shrink-0 flex items-center justify-between gap-3 px-3 bg-[var(--bg-chrome)] border-b border-[var(--border)]">
      {/* Left: Brand wordmark */}
      <div className="flex items-center gap-2 shrink-0 min-w-0">
        <OdiiMark className="w-[18px] h-[18px] text-[var(--ink)] shrink-0" />
        <span className="font-bold text-[15px] tracking-[-0.02em] text-[var(--ink)]">
          ODII
        </span>
        {version && (
          <span className="hidden sm:inline font-mono text-[10.5px] px-1.5 py-0.5 rounded-[3px] bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[var(--ink-muted)] tabular-nums">
            v{version}
          </span>
        )}
      </div>

      {/* Center: 5 Workspace tabs */}
      <nav
        className="flex items-stretch h-full overflow-x-auto no-scrollbar"
        aria-label="Workspaces"
      >
        {TABS.map((tab) => {
          const active = tab.id === activeTab;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onSelectTab(tab.id)}
              className={`relative px-3 h-full flex items-center text-[12.5px] font-medium whitespace-nowrap transition-colors ${
                active
                  ? 'text-[var(--ink)]'
                  : 'text-[var(--ink-muted)] hover:text-[var(--ink-secondary)]'
              }`}
              aria-current={active ? 'page' : undefined}
            >
              {tab.label}
              {active && (
                <span className="absolute left-2 right-2 bottom-0 h-[2px] bg-[var(--accent)]" />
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
          className="flex items-center gap-2 px-2.5 h-8 rounded-[4px] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] border border-[var(--border)] text-[12px] transition-colors max-w-[230px]"
          title="Open model manager"
        >
          <span
            className={`w-1.5 h-1.5 rounded-full shrink-0 ${
              activeModel ? 'bg-[var(--success)]' : 'bg-[var(--ink-muted)]'
            }`}
          />
          {activeModel ? (
            <span className="flex items-center gap-1.5 min-w-0">
              <span className="font-mono font-medium truncate text-[var(--ink)]">
                {activeModel.label}
              </span>
              <span className="hidden md:inline font-mono text-[10.5px] text-[var(--ink-muted)] shrink-0">
                {activeModel.device}
              </span>
              {loadedCount > 1 && (
                <span className="font-mono text-[10.5px] px-1 rounded-[3px] bg-[var(--bg-well)] text-[var(--ink-secondary)] tabular-nums shrink-0">
                  {loadedCount}
                </span>
              )}
            </span>
          ) : (
            <span className="text-[var(--ink-secondary)] truncate">Load model</span>
          )}
          <ChevronDown size={13} strokeWidth={1.7} className="text-[var(--ink-muted)] shrink-0" />
        </button>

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

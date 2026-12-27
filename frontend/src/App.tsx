import { useCallback, useEffect, useRef, useState } from 'react';
import {
  getCatalog,
  getHealth,
  getModels,
  getSamples,
  loadModel,
  unloadModel,
  uploadMedia,
  type LoadModelPayload,
} from './api';
import type {
  Capabilities,
  CatalogModel,
  LoadedModel,
  LocalFile,
  MediaItem,
  Theme,
  WorkspaceId,
} from './types';
import { TopBar } from './components/TopBar';
import { ModelManagerPopover } from './components/ModelManagerPopover';
import { ShortcutsModal } from './components/ShortcutsModal';
import { ToastStack, type ToastItem } from './components/Toast';
import { InspectWorkspace } from './components/workspaces/InspectWorkspace';
import { CompareWorkspace } from './components/workspaces/CompareWorkspace';
import { TrackWorkspace } from './components/workspaces/TrackWorkspace';
import { BenchExportWorkspace } from './components/workspaces/BenchExportWorkspace';
import { CatalogWorkspace } from './components/workspaces/CatalogWorkspace';

const TAB_ORDER: WorkspaceId[] = ['inspect', 'compare', 'track', 'bench', 'catalog'];

export default function App() {
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      const saved = window.localStorage.getItem('odii-theme');
      if (saved === 'paper' || saved === 'darkroom') return saved;
    } catch {
      // Ignore storage errors
    }
    return 'darkroom';
  });

  const [version, setVersion] = useState('');
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceId>('inspect');
  const [modelManagerOpen, setModelManagerOpen] = useState(false);
  const [modelManagerPath, setModelManagerPath] = useState<string | null>(null);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);

  const [loadedModels, setLoadedModels] = useState<LoadedModel[]>([]);
  const [activeModelId, setActiveModelId] = useState<string | null>(null);
  const [catalogModels, setCatalogModels] = useState<CatalogModel[]>([]);
  const [localFiles, setLocalFiles] = useState<LocalFile[]>([]);
  const [samples, setSamples] = useState<MediaItem[]>([]);
  const [uploads, setUploads] = useState<MediaItem[]>([]);
  const [preselectVideo, setPreselectVideo] = useState<{ key: string; nonce: number } | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const toastSeqRef = useRef(1);
  const preselectSeqRef = useRef(0);

  const pushToast = useCallback((kind: ToastItem['kind'], message: string) => {
    const id = toastSeqRef.current++;
    setToasts((prev) => [...prev.slice(-3), { id, kind, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      window.localStorage.setItem('odii-theme', theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  // Initial parallel bootstrap
  useEffect(() => {
    let cancelled = false;
    Promise.allSettled([getHealth(), getCatalog(), getModels(), getSamples()]).then((results) => {
      if (cancelled) return;
      const [healthRes, catalogRes, modelsRes, samplesRes] = results;
      if (healthRes.status === 'fulfilled') {
        setVersion(healthRes.value.version);
        setCapabilities(healthRes.value.capabilities);
      }
      if (catalogRes.status === 'fulfilled') {
        setCatalogModels(catalogRes.value.models);
        setLocalFiles(catalogRes.value.local_files);
      }
      if (modelsRes.status === 'fulfilled') {
        setLoadedModels(modelsRes.value);
        if (modelsRes.value.length > 0) {
          setActiveModelId((prev) => prev || modelsRes.value[0].id);
        }
      }
      if (samplesRes.status === 'fulfilled') {
        setSamples(samplesRes.value);
      }
      if (healthRes.status === 'rejected') {
        pushToast('error', 'Could not reach ODII Studio backend API.');
      }
    });
    return () => {
      cancelled = true;
    };
  }, [pushToast]);

  // Global keyboard shortcuts (1-5 tabs, ?, Esc)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
      } else if (e.key === 'Escape') {
        setShortcutsOpen(false);
        setModelManagerOpen(false);
      } else if (e.key >= '1' && e.key <= '5') {
        const idx = Number(e.key) - 1;
        setActiveTab(TAB_ORDER[idx]);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleLoadModel = useCallback(
    async (payload: LoadModelPayload): Promise<LoadedModel> => {
      const loaded = await loadModel(payload);
      setLoadedModels((prev) => {
        const filtered = prev.filter((m) => m.id !== loaded.id);
        return [...filtered, loaded];
      });
      setActiveModelId(loaded.id);
      return loaded;
    },
    [],
  );

  const openModelManager = useCallback(() => {
    setModelManagerPath(null);
    setModelManagerOpen(true);
    // pick up files that were added since the page opened
    getCatalog().then(
      (catalog) => {
        setCatalogModels(catalog.models);
        setLocalFiles(catalog.local_files);
      },
      () => undefined,
    );
  }, []);

  const closeModelManager = useCallback(() => setModelManagerOpen(false), []);

  /** Open the manager with a file that needs class names or other details. */
  const completeModel = useCallback((path: string) => {
    setModelManagerPath(path);
    setModelManagerOpen(true);
  }, []);

  const handleUnloadModel = useCallback(async (id: string) => {
    await unloadModel(id);
    setLoadedModels((prev) => {
      const next = prev.filter((m) => m.id !== id);
      setActiveModelId((cur) => (cur === id ? next[0]?.id ?? null : cur));
      return next;
    });
  }, []);

  const handleUploadFiles = useCallback(async (files: File[]): Promise<MediaItem[]> => {
    const results: MediaItem[] = [];
    for (const file of files) {
      const uploaded = await uploadMedia(file);
      results.push(uploaded);
    }
    if (results.length > 0) {
      setUploads((prev) => [...results, ...prev]);
    }
    return results;
  }, []);

  const handleTrackVideo = useCallback((key: string) => {
    preselectSeqRef.current += 1;
    setPreselectVideo({ key, nonce: preselectSeqRef.current });
    setActiveTab('track');
  }, []);

  const activeModel = loadedModels.find((m) => m.id === activeModelId) || loadedModels[0] || null;

  return (
    <div className="h-[100dvh] w-screen overflow-hidden flex flex-col bg-[var(--bg-canvas)] text-[var(--ink)]">
      <TopBar
        version={version}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        activeModel={activeModel}
        loadedCount={loadedModels.length}
        onOpenModelManager={openModelManager}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'darkroom' ? 'paper' : 'darkroom'))}
        onOpenShortcuts={() => setShortcutsOpen(true)}
      />

      <main className="flex-1 min-h-0 overflow-hidden">
        <div className={activeTab === 'inspect' ? 'h-full' : 'hidden'}>
          <InspectWorkspace
            loadedModels={loadedModels}
            activeModel={activeModel}
            onSelectModel={setActiveModelId}
            onOpenModelManager={openModelManager}
            catalogModels={catalogModels}
            localFiles={localFiles}
            onQuickLoadModel={handleLoadModel}
            onCompleteModel={completeModel}
            samples={samples}
            uploads={uploads}
            onUploadFiles={handleUploadFiles}
            onTrackVideo={handleTrackVideo}
            onToast={pushToast}
            isActiveTab={activeTab === 'inspect'}
          />
        </div>

        <div className={activeTab === 'compare' ? 'h-full' : 'hidden'}>
          <CompareWorkspace
            loadedModels={loadedModels}
            activeModel={activeModel}
            onOpenModelManager={openModelManager}
            samples={samples}
            uploads={uploads}
            onToast={pushToast}
          />
        </div>

        <div className={activeTab === 'track' ? 'h-full' : 'hidden'}>
          <TrackWorkspace
            loadedModels={loadedModels}
            activeModel={activeModel}
            onOpenModelManager={openModelManager}
            samples={samples}
            uploads={uploads}
            onUploadFiles={handleUploadFiles}
            preselectVideo={preselectVideo}
            onToast={pushToast}
          />
        </div>

        <div className={activeTab === 'bench' ? 'h-full' : 'hidden'}>
          <BenchExportWorkspace
            loadedModels={loadedModels}
            activeModel={activeModel}
            onOpenModelManager={openModelManager}
            onQuickLoadModel={handleLoadModel}
            onSelectActiveModel={setActiveModelId}
            samples={samples}
            onToast={pushToast}
          />
        </div>

        <div className={activeTab === 'catalog' ? 'h-full' : 'hidden'}>
          <CatalogWorkspace
            catalogModels={catalogModels}
            localFiles={localFiles}
            onLoadModel={handleLoadModel}
            onCompleteModel={completeModel}
            onSelectActiveAndInspect={(id) => {
              setActiveModelId(id);
              setActiveTab('inspect');
            }}
            onOpenModelManager={openModelManager}
            onToast={pushToast}
          />
        </div>
      </main>

      <ModelManagerPopover
        open={modelManagerOpen}
        onClose={closeModelManager}
        initialPath={modelManagerPath}
        loadedModels={loadedModels}
        activeModelId={activeModel?.id ?? null}
        onSelectActive={setActiveModelId}
        catalogModels={catalogModels}
        localFiles={localFiles}
        capabilities={capabilities}
        onLoadModel={handleLoadModel}
        onUnloadModel={handleUnloadModel}
      />

      {shortcutsOpen && (
        <ShortcutsModal version={version} onClose={() => setShortcutsOpen(false)} />
      )}

      <ToastStack
        items={toasts}
        onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))}
      />
    </div>
  );
}

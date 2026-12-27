import { useEffect, useId, useRef, useState } from 'react';
import { AlertTriangle, Check, ChevronRight, FolderOpen, Loader2 } from 'lucide-react';
import {
  ApiError,
  inspectModel,
  uploadModelFile,
  type LoadModelPayload,
} from '../api';
import type { LoadedModel, ModelFileInfo } from '../types';

const MODEL_FILES = '.onnx,.pt,.pth,.ckpt,.weights';
const NAMES_FILES = '.yaml,.yml,.txt,.names';

/** A file on this computer: `path` is sent to the server, `label` is what the user sees. */
interface PickedFile {
  path: string;
  label: string;
}

interface FileFieldProps {
  id: string;
  value: string;
  placeholder: string;
  accept: string;
  buttonLabel: string;
  onType: (text: string) => void;
  onPick: (file: PickedFile) => void;
  onError: (message: string) => void;
  invalid?: boolean;
  inputRef?: React.RefObject<HTMLInputElement | null>;
}

/** A text box for a path, next to a button that opens the file picker. */
function FileField({
  id,
  value,
  placeholder,
  accept,
  buttonLabel,
  onType,
  onPick,
  onError,
  invalid,
  inputRef,
}: FileFieldProps) {
  const pickerRef = useRef<HTMLInputElement | null>(null);
  const [copying, setCopying] = useState(false);

  async function handlePick(file: File) {
    setCopying(true);
    try {
      const saved = await uploadModelFile(file);
      onPick({ path: saved.path, label: saved.name });
    } catch (err) {
      onError(err instanceof Error ? err.message : `Could not open ${file.name}`);
    } finally {
      setCopying(false);
    }
  }

  return (
    <div className="flex gap-2">
      <input
        id={id}
        ref={inputRef}
        type="text"
        value={value}
        spellCheck={false}
        autoComplete="off"
        aria-invalid={invalid || undefined}
        onChange={(e) => onType(e.target.value)}
        placeholder={placeholder}
        className="odii-input flex-1 min-w-0 h-8 px-2.5 text-[12px] font-mono"
      />
      <input
        ref={pickerRef}
        type="file"
        accept={accept}
        className="hidden"
        tabIndex={-1}
        aria-hidden="true"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          if (file) void handlePick(file);
        }}
      />
      <button
        type="button"
        disabled={copying}
        onClick={() => pickerRef.current?.click()}
        aria-label={buttonLabel}
        className="odii-btn-secondary h-8 px-2.5 text-[12px] shrink-0 flex items-center gap-1.5"
      >
        {copying ? (
          <Loader2 size={13} className="animate-spin" />
        ) : (
          <FolderOpen size={13} strokeWidth={1.7} />
        )}
        {copying ? 'Opening' : 'Choose'}
      </button>
    </div>
  );
}

/** What was typed or picked; a picked file shows its name while its path is sent. */
type FieldValue = PickedFile;
const EMPTY: FieldValue = { path: '', label: '' };
const typed = (text: string): FieldValue => ({ path: text, label: text });

export function describeModelFile(info: {
  title: string | null;
  num_classes: number | null;
  input_size?: number | null;
}): string {
  return [
    info.title,
    info.num_classes ? `${info.num_classes} ${info.num_classes === 1 ? 'class' : 'classes'}` : null,
    info.input_size ? `${info.input_size} px` : null,
  ]
    .filter(Boolean)
    .join(', ');
}

function fallbackNames(count: number): string {
  if (count === 1) return 'class_0';
  return count === 2 ? 'class_0 and class_1' : `class_0 to class_${count - 1}`;
}

interface LoadModelFormProps {
  /** A file chosen elsewhere in the app, to look at and complete here. */
  initialFile: { path: string } | null;
  onLoadModel: (payload: LoadModelPayload) => Promise<LoadedModel>;
  onLoaded: (model: LoadedModel) => void;
}

export function LoadModelForm({ initialFile, onLoadModel, onLoaded }: LoadModelFormProps) {
  const ids = useId();
  const [target, setTarget] = useState<FieldValue>(EMPTY);
  const [weights, setWeights] = useState<FieldValue>(EMPTY);
  const [names, setNames] = useState<FieldValue>(EMPTY);
  const [config, setConfig] = useState<FieldValue>(EMPTY);
  const [exp, setExp] = useState<FieldValue>(EMPTY);
  const [size, setSize] = useState('');
  const [device, setDevice] = useState('auto');
  const [trust, setTrust] = useState(false);
  const [trustPrompt, setTrustPrompt] = useState<string | null>(null);

  const [info, setInfo] = useState<ModelFileInfo | null>(null);
  const [checking, setChecking] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const targetRef = useRef<HTMLInputElement | null>(null);
  const namesRef = useRef<HTMLInputElement | null>(null);
  const focusNamesRef = useRef(false);

  function chooseTarget(value: FieldValue) {
    setTarget(value);
    // the other fields describe the previous file
    setWeights(EMPTY);
    setNames(EMPTY);
    setConfig(EMPTY);
    setExp(EMPTY);
    setSize('');
    setTrust(false);
    setTrustPrompt(null);
    setError(null);
  }

  useEffect(() => {
    if (!initialFile) return;
    // the end of a long path is what tells files apart
    const label = initialFile.path.split(/[\\/]/).filter(Boolean).pop() ?? initialFile.path;
    chooseTarget({ path: initialFile.path, label });
    focusNamesRef.current = true;
  }, [initialFile]);

  // Look at the file a moment after the last change
  useEffect(() => {
    const path = target.path.trim();
    if (!path) {
      setInfo(null);
      setChecking(false);
      return;
    }
    let stale = false;
    setChecking(true);
    const timer = window.setTimeout(async () => {
      try {
        const next = await inspectModel({
          model: path,
          names: names.path.trim() || undefined,
          config: config.path.trim() || undefined,
          exp: exp.path.trim() || undefined,
        });
        if (stale) return;
        setInfo(next);
        setError(null);
      } catch (err) {
        if (stale) return;
        setInfo(null);
        setError(err instanceof Error ? err.message : 'Could not read this file');
      } finally {
        if (!stale) setChecking(false);
      }
    }, 300);
    return () => {
      stale = true;
      window.clearTimeout(timer);
    };
  }, [target.path, names.path, config.path, exp.path]);

  useEffect(() => {
    if (!info || !focusNamesRef.current) return;
    focusNamesRef.current = false;
    (info.needs.includes('names') ? namesRef.current : targetRef.current)?.focus();
  }, [info]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const loaded = await onLoadModel({
        model: target.path.trim(),
        weights: weights.path.trim() || undefined,
        names: names.path.trim() || undefined,
        config: config.path.trim() || undefined,
        exp: exp.path.trim() || undefined,
        size: size ? Number(size) : undefined,
        device,
        trust,
      });
      chooseTarget(EMPTY);
      onLoaded(loaded);
    } catch (err) {
      if (err instanceof ApiError && err.code === 'TRUST_REQUIRED') {
        setTrustPrompt(err.message);
      } else {
        setError(err instanceof Error ? err.message : 'Failed to load model');
      }
    } finally {
      setLoading(false);
    }
  }

  const needs = info?.needs ?? [];
  const isName = info?.kind === 'name';
  const showNames = needs.includes('names') || Boolean(names.path) || Boolean(info?.class_names);
  const showConfig = needs.includes('config') || Boolean(config.path);
  const showExp = needs.includes('exp') || Boolean(exp.path);
  const count = info?.num_classes ?? null;
  const given = info?.given_names?.length ?? 0;
  const blocked =
    !info ||
    checking ||
    Boolean(info.problem) ||
    Boolean(info.names_problem) ||
    needs.includes('config') ||
    needs.includes('exp') ||
    (isName && !info.auto_download && !weights.path.trim()) ||
    (Boolean(trustPrompt) && !trust);

  // Say why Load model is off when no message above already does
  let blockedReason: string | null = null;
  if (target.path.trim() && !checking && !error && !info?.problem && !info?.names_problem) {
    if (needs.includes('config')) blockedReason = 'Add the .cfg file above to load the model.';
    else if (needs.includes('exp'))
      blockedReason = 'Add the experiment file above to load the model.';
    else if (isName && !info?.auto_download && !weights.path.trim())
      blockedReason = 'Add a weights file above to load the model.';
    else if (trustPrompt && !trust) blockedReason = 'Tick "I trust this file" to load the model.';
  }

  const labelClass = 'block text-[12px] font-medium text-[var(--ink-secondary)] mb-1';
  const hintClass = 'mt-1 text-[11.5px] leading-snug text-[var(--ink-muted)]';

  const namesField = (
    <div>
      <label htmlFor={`${ids}-names`} className={labelClass}>
        Class names
      </label>
      <FileField
        id={`${ids}-names`}
        inputRef={namesRef}
        value={names.label}
        placeholder="cat, dog, bird"
        accept={NAMES_FILES}
        buttonLabel="Choose a class names file"
        onType={(text) => setNames(typed(text))}
        onPick={setNames}
        onError={setError}
        invalid={Boolean(info?.names_problem)}
      />
      {info?.names_problem ? (
        <p className="mt-1 text-[11.5px] leading-snug text-[var(--danger)]" role="alert">
          {info.names_problem}
        </p>
      ) : given > 0 ? (
        <p className={hintClass}>
          {given} {given === 1 ? 'name' : 'names'}: {info?.given_names?.slice(0, 6).join(', ')}
          {given > 6 ? ', ...' : ''}
        </p>
      ) : info?.class_names ? (
        <p className={hintClass}>
          Leave this empty to use the names in the file: {info.class_names.slice(0, 6).join(', ')}
          {info.class_names.length > 6 ? ', ...' : ''}
        </p>
      ) : (
        <p className={hintClass}>
          This file doesn&apos;t name its classes. Type the names in training order, or choose your
          data.yaml or a text file.
          {count ? ` Without names, you'll see ${fallbackNames(count)}.` : ''}
        </p>
      )}
    </div>
  );

  return (
    <form onSubmit={handleSubmit} className="space-y-3">
      <div>
        <label htmlFor={`${ids}-target`} className={labelClass}>
          Model file or name
        </label>
        <FileField
          id={`${ids}-target`}
          inputRef={targetRef}
          value={target.label}
          placeholder="runs/train/best.onnx"
          accept={MODEL_FILES}
          buttonLabel="Choose a model file"
          onType={(text) => chooseTarget(typed(text))}
          onPick={chooseTarget}
          onError={setError}
        />
        {!target.path && !error && (
          <p className={hintClass}>
            Choose an .onnx, .pt, .pth or .weights file. You can also type the path of a model
            folder or bundle, or a built-in name such as rfdetr-s.
          </p>
        )}
        <div aria-live="polite">
          {target.path && checking && (
            <p className={`${hintClass} flex items-center gap-1.5`}>
              <Loader2 size={12} className="animate-spin" />
              Reading the file
            </p>
          )}
          {info && !checking && !info.problem && (
            <p className="mt-1.5 flex items-center gap-1.5 text-[12px] text-[var(--ink)]">
              <Check size={13} strokeWidth={2.2} className="shrink-0 text-[var(--success)]" />
              {isName ? `Built-in model ${info.model}` : describeModelFile(info)}
            </p>
          )}
          {info?.problem && !checking && (
            <div className="mt-1.5 flex items-start gap-2 px-2.5 py-2 rounded-[4px] border border-[var(--warning)] bg-[var(--warning-soft)] text-[12px] leading-snug">
              <AlertTriangle
                size={14}
                strokeWidth={1.7}
                className="shrink-0 mt-px text-[var(--warning)]"
              />
              <span className="min-w-0 break-words">{info.problem}</span>
            </div>
          )}
        </div>
      </div>

      {info && !info.problem && (
        <>
          {isName && !info.auto_download && (
            <div>
              <label htmlFor={`${ids}-weights`} className={labelClass}>
                Weights file
              </label>
              <FileField
                id={`${ids}-weights`}
                value={weights.label}
                placeholder="weights/yolox_s.pth"
                accept={MODEL_FILES}
                buttonLabel="Choose a weights file"
                onType={(text) => setWeights(typed(text))}
                onPick={setWeights}
                onError={setError}
              />
            </div>
          )}

          {showConfig && (
            <div>
              <label htmlFor={`${ids}-config`} className={labelClass}>
                Darknet .cfg file
              </label>
              <FileField
                id={`${ids}-config`}
                value={config.label}
                placeholder="my_yolov4.cfg"
                accept=".cfg"
                buttonLabel="Choose a Darknet .cfg file"
                onType={(text) => setConfig(typed(text))}
                onPick={setConfig}
                onError={setError}
              />
              <p className={hintClass}>
                A .weights file doesn&apos;t describe its network, so ODII needs the .cfg you
                trained it with.
              </p>
            </div>
          )}

          {showExp && (
            <div>
              <label htmlFor={`${ids}-exp`} className={labelClass}>
                YOLOX experiment file
              </label>
              <FileField
                id={`${ids}-exp`}
                value={exp.label}
                placeholder="my_exp.py"
                accept=".py"
                buttonLabel="Choose a YOLOX experiment file"
                onType={(text) => setExp(typed(text))}
                onPick={setExp}
                onError={setError}
              />
              <p className={hintClass}>
                This model isn&apos;t a standard YOLOX size. ODII runs this Python file, so only
                use one you trust.
              </p>
            </div>
          )}

          {needs.includes('names') && namesField}

          <details className="group">
            <summary className="list-none cursor-pointer inline-flex items-center gap-1 text-[12px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink)]">
              <ChevronRight
                size={13}
                strokeWidth={2}
                className="transition-transform group-open:rotate-90"
              />
              More options
            </summary>
            <div className="mt-2.5 space-y-3">
              {showNames && !needs.includes('names') && !isName && namesField}
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label htmlFor={`${ids}-size`} className={labelClass}>
                    Input size
                  </label>
                  <input
                    id={`${ids}-size`}
                    type="number"
                    min={32}
                    step={32}
                    value={size}
                    onChange={(e) => setSize(e.target.value)}
                    placeholder={info.input_size ? String(info.input_size) : 'Automatic'}
                    className="odii-input w-full h-8 px-2.5 text-[12px] font-mono"
                  />
                </div>
                <div>
                  <label htmlFor={`${ids}-device`} className={labelClass}>
                    Device
                  </label>
                  <select
                    id={`${ids}-device`}
                    value={device}
                    onChange={(e) => setDevice(e.target.value)}
                    className="odii-select w-full h-8 px-2 text-[12px]"
                  >
                    <option value="auto">Automatic</option>
                    <option value="cpu">CPU</option>
                    <option value="mps">Apple GPU (mps)</option>
                    <option value="cuda">NVIDIA GPU (cuda)</option>
                  </select>
                </div>
              </div>
              <p className={hintClass}>
                Set the input size only if you trained at a different one than ODII picks.
              </p>
            </div>
          </details>
        </>
      )}

      {trustPrompt && (
        <div className="p-2.5 rounded-[4px] border border-[var(--warning)] bg-[var(--warning-soft)] space-y-2">
          <div className="flex items-start gap-2 text-[12px]">
            <AlertTriangle
              size={14}
              strokeWidth={1.7}
              className="text-[var(--warning)] shrink-0 mt-px"
            />
            <p className="leading-snug">
              Loading this file can run code that is stored in it. Continue only if you trust where
              it came from.
            </p>
          </div>
          <label className="flex items-center gap-2 text-[12px] cursor-pointer">
            <input
              type="checkbox"
              className="odii-check"
              checked={trust}
              onChange={(e) => setTrust(e.target.checked)}
            />
            <span>I trust this file</span>
          </label>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="px-2.5 py-2 rounded-[4px] border border-[var(--danger)] bg-[var(--danger-soft)] text-[12px] leading-snug break-words"
        >
          {error}
        </div>
      )}

      <button
        type="submit"
        disabled={blocked || loading}
        className="odii-btn-primary w-full h-8 flex items-center justify-center gap-1.5 px-3 text-[12.5px]"
      >
        {loading && <Loader2 size={14} className="animate-spin" />}
        {loading ? 'Loading model' : 'Load model'}
      </button>
      {blockedReason && <p className={hintClass}>{blockedReason}</p>}
    </form>
  );
}

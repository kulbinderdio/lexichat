import { useState } from "react";
import { NUMBER_LIMITS, type ModelLimits } from "./modelLimits";

/** One model's own limits, shown under its row in Admin → Models (harness item 23). */
export function ModelLimitsForm({ model, limits, onChange, onClear }: {
  model: string;
  limits: ModelLimits;
  onChange: <K extends keyof ModelLimits>(key: K, value: ModelLimits[K] | undefined) => void;
  onClear: () => void;
}) {
  const row = { display: "flex", alignItems: "center", gap: 12, fontSize: 12 } as const;
  const hint = { display: "block", fontSize: 11, color: "var(--text-tertiary)" } as const;
  const field = { flex: "none", width: 130, padding: "4px 8px", fontSize: 12 } as const;
  return (
    <div role="group" aria-label={`Limits for ${model}`}
      style={{ display: "flex", flexDirection: "column", gap: 9, padding: "10px 16px 12px 40px", background: "var(--surface2)" }}>
      <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
        These apply whenever this model runs. Leave a field empty to keep the usual value. A scheduled job picks up changes when you next save it.
      </div>
      {NUMBER_LIMITS.map(f => (
        <label key={f.key} style={row}>
          <span style={{ flex: 1 }}>{f.label}<span style={hint}>{f.hint}</span></span>
          <NumberField value={limits[f.key]} max={f.max} placeholder={f.usual} style={field}
            onChange={v => onChange(f.key, v)} />
        </label>
      ))}
      <label style={row}>
        <span style={{ flex: 1 }}>Reasoning
          <span style={hint}>Whether the model thinks before it answers. The chat&apos;s own setting comes first.</span>
        </span>
        <select className="admin-input" style={field} value={limits.reasoning ?? ""}
          onChange={e => onChange("reasoning", (e.target.value || undefined) as ModelLimits["reasoning"])}>
          <option value="">usual</option>
          <option value="on">On</option>
          <option value="off">Off</option>
        </select>
      </label>
      {Object.keys(limits).length > 0 && (
        <button className="link-btn" style={{ alignSelf: "flex-start" }} onClick={onClear}>Clear all</button>
      )}
    </div>
  );
}

/** Holds what is being typed, so clearing the field to type a new number works. */
function NumberField({ value, max, placeholder, style, onChange }: {
  value?: number; max: number; placeholder: string; style: React.CSSProperties; onChange: (v: number | undefined) => void;
}) {
  const [text, setText] = useState(value === undefined ? "" : String(value));
  const [shown, setShown] = useState(value);
  // Changed from outside, e.g. by "Clear all".
  if (shown !== value) { setShown(value); setText(value === undefined ? "" : String(value)); }
  return (
    <input className="admin-input" type="text" inputMode="numeric" style={style} value={text} placeholder={placeholder}
      onChange={e => {
        const digits = e.target.value.replace(/\D/g, "");
        const n = digits && Number(digits) > 0 ? Math.min(max, Number(digits)) : undefined;
        setText(n === undefined ? digits : String(n));
        setShown(n);
        onChange(n);
      }} />
  );
}

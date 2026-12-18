// Secrets in the system keychain (harness item 7).
//
// Settings in localStorage and jobs sent to Rust hold only `keychain:<path>` references. The
// values go to Rust (store_secrets), which keeps them in the OS keychain and swaps a reference
// for its value just before a request. Mirrors `secrets::externalize` in src-tauri/src/secrets.rs.
import { invoke } from "@tauri-apps/api/core";

export const REF_PREFIX = "keychain:";
export const isRef = (v: unknown): v is string => typeof v === "string" && v.startsWith(REF_PREFIX);

/** Fields that hold a secret wherever they appear (auth configs, servers, legacy settings). */
export const SECRET_FIELDS = new Set([
  "bearer_token", "api_key_value", "basic_password", "client_secret", "access_token", "refresh_token",
  "apiKey", "api_key",
]);

/** Replace every plain-text secret in `value` with a reference under `prefix`. Secrets are the
 *  SECRET_FIELDS and every value of an `env` object. Array items are addressed by `id` (else
 *  index), so the same field always gets the same reference. Returns a copy; `value` is untouched. */
export function externalize<T>(value: T, prefix: string): { stored: T; secrets: Record<string, string> } {
  const secrets: Record<string, string> = {};
  const walk = (v: unknown, path: string, inEnv: boolean): unknown => {
    if (Array.isArray(v)) {
      return v.map((x, i) => {
        const id = x && typeof x === "object" && typeof (x as { id?: unknown }).id === "string"
          ? (x as { id: string }).id : String(i);
        return walk(x, `${path}/${id}`, false);
      });
    }
    if (v && typeof v === "object") {
      const out: Record<string, unknown> = {};
      for (const [k, x] of Object.entries(v as Record<string, unknown>)) {
        const p = `${path}/${k}`;
        if (typeof x === "string" && (inEnv || SECRET_FIELDS.has(k)) && x !== "" && !isRef(x)) {
          const ref = REF_PREFIX + p;
          secrets[ref] = x;
          out[k] = ref;
        } else {
          out[k] = walk(x, p, k === "env");
        }
      }
      return out;
    }
    return v;
  };
  return { stored: walk(value, prefix, false) as T, secrets };
}

export interface StoreOutcome { saved: number; problem?: string | null }

/** Hand secrets to Rust for the keychain. A problem (no keychain, or it is locked) is announced
 *  with a `lexi-secrets-problem` window event; nothing is ever written in plain text. */
export async function storeSecrets(secrets: Record<string, string>): Promise<StoreOutcome> {
  if (Object.keys(secrets).length === 0) return { saved: 0 };
  try {
    const out = await invoke<StoreOutcome>("store_secrets", { args: { secrets } });
    if (out?.problem) window.dispatchEvent(new CustomEvent("lexi-secrets-problem", { detail: out.problem }));
    return out ?? { saved: 0 };
  } catch (e) {
    const problem = `LexiChat couldn't save keys to the system keychain (${String(e)}).`;
    window.dispatchEvent(new CustomEvent("lexi-secrets-problem", { detail: problem }));
    return { saved: 0, problem };
  }
}

import type { AppSettings, Profile } from "./AdminPanel";

/**
 * Which files the file tools may touch for a profile — one rule for chat and jobs (harness item 2).
 *
 * - A profile with no folder list of its own (`allowedDirs` unset) inherits the global folders and
 *   the global full-disk-access switch.
 * - A profile with its own list — even an empty one — gets exactly that list and never full disk
 *   access. An imported profile always starts with an explicit empty list, so it can touch nothing
 *   until the user adds a folder.
 * - An empty result with `fullDiskAccess: false` means no file access at all (files attached to a
 *   chat stay readable; the backend adds them separately).
 */
export interface FileAccess {
  dirs: string[];
  fullDiskAccess: boolean;
}

export function fileAccessFor(
  profile: Pick<Profile, "allowedDirs"> | undefined | null,
  settings: Pick<AppSettings, "allowedDirs" | "fullDiskAccess">,
): FileAccess {
  if (profile && profile.allowedDirs !== undefined) {
    return { dirs: profile.allowedDirs, fullDiskAccess: false };
  }
  return { dirs: settings.allowedDirs ?? [], fullDiskAccess: settings.fullDiskAccess === true };
}

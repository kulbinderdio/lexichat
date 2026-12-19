//! Getting the user's attention when LexiChat is waiting for them: an approval prompt or a key.
//!
//! A chat left working in the background used to stall silently on a prompt nobody saw. While a
//! prompt waits:
//! - the Dock icon shows a badge with the number waiting (macOS, Linux);
//! - the menu-bar icon switches to an attention version with the count beside it, its tooltip
//!   says so, and its menu gains "Review request…";
//! and when the prompt first appears with LexiChat not in front:
//! - the Dock icon bounces once (macOS) or the taskbar button flashes (Windows);
//! - a system notification names the request, unless switched off in Settings.
//!
//! [`prompt_waiting`] returns a guard; dropping it (answered, timed out, stopped) takes the
//! signals down, so no path can leave a stale badge.

use std::sync::atomic::Ordering::SeqCst;
use tauri::{AppHandle, Manager, Runtime};

/// A prompt the user has not answered yet. Drop it once the prompt is gone.
#[must_use = "the prompt counts as waiting only while this guard lives"]
pub struct Waiting<R: Runtime> {
    app: AppHandle<R>,
}

impl<R: Runtime> Drop for Waiting<R> {
    fn drop(&mut self) {
        if let Some(st) = self.app.try_state::<crate::AppState>() {
            let _ = st.waiting_prompts.fetch_update(SeqCst, SeqCst, |n| Some(n.saturating_sub(1)));
        }
        refresh(&self.app);
    }
}

/// Count a prompt as waiting and signal it. `what` is the one line a notification shows, e.g.
/// "Run a tool on OSInt Tools?"; it must not carry the call's arguments.
pub fn prompt_waiting<R: Runtime>(app: &AppHandle<R>, what: &str) -> Waiting<R> {
    if let Some(st) = app.try_state::<crate::AppState>() {
        st.waiting_prompts.fetch_add(1, SeqCst);
    }
    refresh(app);
    let window = app.get_webview_window("main");
    let in_front = window.as_ref()
        .is_some_and(|w| w.is_visible().unwrap_or(false) && w.is_focused().unwrap_or(false));
    if !in_front {
        if let Some(w) = &window {
            // Informational: one bounce on macOS (Critical keeps bouncing until clicked).
            let _ = w.request_user_attention(Some(tauri::UserAttentionType::Informational));
        }
        notify(app, what);
    }
    Waiting { app: app.clone() }
}

/// How many prompts are waiting.
pub fn waiting<R: Runtime>(app: &AppHandle<R>) -> usize {
    app.try_state::<crate::AppState>().map(|s| s.waiting_prompts.load(SeqCst)).unwrap_or(0)
}

/// Bring the badge and the menu-bar icon in line with the number waiting.
fn refresh<R: Runtime>(app: &AppHandle<R>) {
    let n = waiting(app);
    if let Some(w) = app.get_webview_window("main") {
        // Not supported on Windows (an error, ignored): the taskbar flash and tray cover it there.
        let _ = w.set_badge_count(if n > 0 { Some(n as i64) } else { None });
    }
    if let Some(st) = app.try_state::<crate::AppState>() {
        if let Some(tray) = st.tray.lock().unwrap().as_ref() {
            crate::show_tray_attention(tray, n);
        }
    }
}

fn notify<R: Runtime>(app: &AppHandle<R>, what: &str) {
    let on = app.try_state::<crate::AppState>().is_some_and(|s| s.notify_prompts.load(SeqCst));
    if !on { return; }
    // Tests never show a real notification; they read what would have been shown.
    #[cfg(test)]
    NOTIFIED.with(|n| n.borrow_mut().push(what.to_string()));
    #[cfg(not(test))]
    if let Some(n) = app.try_state::<tauri_plugin_notification::Notification<R>>() {
        let _ = n.builder().title("LexiChat needs your OK").body(what).show();
    }
}

#[cfg(test)]
thread_local! {
    static NOTIFIED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The notifications this thread would have shown, oldest first (tests only).
#[cfg(test)]
pub fn take_notified() -> Vec<String> {
    NOTIFIED.with(|n| std::mem::take(&mut *n.borrow_mut()))
}

/// The menu-bar icon with an amber dot in its top-right corner, cut out from the icon by a
/// transparent ring so it reads on light and dark menu bars.
pub fn with_attention_dot(base: &tauri::image::Image<'_>) -> tauri::image::Image<'static> {
    let (w, h) = (base.width(), base.height());
    let mut px = base.rgba().to_vec();
    let size = w.min(h) as f32;
    let r = size * 0.22;
    let ring = size * 0.06;
    let (cx, cy) = (w as f32 - r - 1.0, r + 1.0);
    for y in 0..h {
        for x in 0..w {
            let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
            let i = ((y * w + x) * 4) as usize;
            if d <= r {
                px[i..i + 4].copy_from_slice(&[245, 158, 11, 255]);
            } else if d <= r + ring {
                px[i + 3] = 0;
            }
        }
    }
    tauri::image::Image::new_owned(px, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_attention_dot_is_amber_in_the_corner_and_leaves_the_rest_alone() {
        let base = tauri::image::Image::new_owned(vec![10; 64 * 64 * 4], 64, 64);
        let dotted = with_attention_dot(&base);
        let px = |x: u32, y: u32| { let i = ((y * 64 + x) * 4) as usize; dotted.rgba()[i..i + 4].to_vec() };
        assert_eq!(px(48, 15), vec![245, 158, 11, 255], "top-right corner is the dot");
        assert_eq!(px(5, 60), vec![10, 10, 10, 10], "the rest of the icon is untouched");
        assert_eq!(px(48, 32)[3], 0, "a transparent ring separates the dot from the icon");
    }

    #[test]
    fn a_waiting_prompt_is_counted_until_it_goes_and_notifies_once() {
        let app = crate::test_rig::mock_app_with_state();
        let h = app.handle().clone();
        take_notified();
        let first = prompt_waiting(&h, "Run a tool on OSInt Tools?");
        let second = prompt_waiting(&h, "Enter the key for Companies House");
        assert_eq!(waiting(&h), 2);
        assert_eq!(take_notified(), ["Run a tool on OSInt Tools?", "Enter the key for Companies House"]);
        drop(first);
        assert_eq!(waiting(&h), 1);
        drop(second);
        assert_eq!(waiting(&h), 0, "answered, timed out or stopped: nothing left waiting");
    }

    #[test]
    fn notifications_can_be_switched_off() {
        let app = crate::test_rig::mock_app_with_state();
        let h = app.handle().clone();
        app.state::<crate::AppState>().notify_prompts.store(false, SeqCst);
        take_notified();
        let w = prompt_waiting(&h, "Delete this file?");
        assert!(take_notified().is_empty());
        assert_eq!(waiting(&h), 1, "the badge and menu-bar icon still show it");
        drop(w);
    }
}

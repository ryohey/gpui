//! Native context menus: a Win32 popup menu tracked with `TrackPopupMenuEx`.

use gpui::{KeybindingKeystroke, Pixels, PlatformContextMenuItem, Point};
use gpui_util::ResultExt;
use windows::{
    Win32::{
        Foundation::{HWND, POINT},
        Graphics::Gdi::ClientToScreen,
        UI::WindowsAndMessaging::*,
    },
    core::{HSTRING, Result},
};

/// Shows `items` at `position` (logical window coordinates) over `hwnd`, and returns the id
/// of the chosen item. `TrackPopupMenuEx` pumps messages until the menu closes, so call it
/// outside any GPUI update.
///
/// # Safety
///
/// `hwnd` must be a live window.
pub(crate) unsafe fn track(
    hwnd: HWND,
    position: Point<Pixels>,
    scale_factor: f32,
    items: &[PlatformContextMenuItem],
) -> Option<usize> {
    // SAFETY: The caller keeps `hwnd` alive; the menu is ours and destroyed here.
    unsafe {
        let menu = build_menu(items).log_err()?;
        let mut point = POINT {
            x: (f32::from(position.x) * scale_factor).round() as i32,
            y: (f32::from(position.y) * scale_factor).round() as i32,
        };
        let _ = ClientToScreen(hwnd, &mut point);
        // A menu of a window that is not in the foreground does not close when the user
        // clicks elsewhere.
        let _ = SetForegroundWindow(hwnd);
        let command = TrackPopupMenuEx(
            menu,
            (TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_NONOTIFY).0,
            point.x,
            point.y,
            hwnd,
            None,
        );
        DestroyMenu(menu).log_err();
        // Commands are ids plus one: zero means that nothing was chosen.
        usize::try_from(command.0).ok()?.checked_sub(1)
    }
}

fn build_menu(items: &[PlatformContextMenuItem]) -> Result<HMENU> {
    // SAFETY: Creates and fills a menu that only this function and its caller hold.
    unsafe {
        let menu = CreatePopupMenu()?;
        for item in items {
            if let Err(error) = append_item(menu, item) {
                DestroyMenu(menu).log_err();
                return Err(error);
            }
        }
        Ok(menu)
    }
}

fn append_item(menu: HMENU, item: &PlatformContextMenuItem) -> Result<()> {
    // SAFETY: `menu` is a live menu built by `build_menu`; the item text is copied by
    // AppendMenuW before it returns.
    unsafe {
        match item {
            PlatformContextMenuItem::Separator => AppendMenuW(menu, MF_SEPARATOR, 0, None),
            PlatformContextMenuItem::Item {
                id,
                label,
                keystroke,
                checked,
                disabled,
            } => {
                let mut flags = MF_STRING;
                if *checked {
                    flags |= MF_CHECKED;
                }
                if *disabled {
                    flags |= MF_GRAYED;
                }
                let mut text = escape_label(label);
                if let Some(keystroke) = keystroke {
                    text.push('\t');
                    text.push_str(&keystroke_text(keystroke));
                }
                AppendMenuW(menu, flags, id + 1, &HSTRING::from(text))
            }
            PlatformContextMenuItem::Submenu {
                label,
                items,
                disabled,
            } => {
                let submenu = build_menu(items)?;
                let mut flags = MF_POPUP;
                if *disabled {
                    flags |= MF_GRAYED;
                }
                // The parent menu owns the submenu from here: DestroyMenu frees both.
                AppendMenuW(
                    menu,
                    flags,
                    submenu.0 as usize,
                    &HSTRING::from(escape_label(label)),
                )
            }
        }
    }
}

/// `&` marks the access key in a menu item's text: show it as itself.
fn escape_label(label: &str) -> String {
    label.replace('&', "&&")
}

/// The text Windows menus show for a shortcut, such as `Ctrl+Shift+Z`.
fn keystroke_text(keystroke: &KeybindingKeystroke) -> String {
    let modifiers = keystroke.modifiers();
    let mut text = String::new();
    for (on, name) in [
        (modifiers.control, "Ctrl+"),
        (modifiers.alt, "Alt+"),
        (modifiers.shift, "Shift+"),
        (modifiers.platform, "Win+"),
    ] {
        if on {
            text.push_str(name);
        }
    }
    text.push_str(&key_text(keystroke.key()));
    text
}

fn key_text(key: &str) -> String {
    match key {
        "backspace" => "Backspace".into(),
        "delete" => "Del".into(),
        "escape" => "Esc".into(),
        "enter" => "Enter".into(),
        "tab" => "Tab".into(),
        "space" => "Space".into(),
        "up" => "Up".into(),
        "down" => "Down".into(),
        "left" => "Left".into(),
        "right" => "Right".into(),
        "pageup" => "PgUp".into(),
        "pagedown" => "PgDn".into(),
        "home" => "Home".into(),
        "end" => "End".into(),
        "insert" => "Ins".into(),
        key => {
            let mut chars = key.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().chain(chars).collect(),
                None => String::new(),
            }
        }
    }
}

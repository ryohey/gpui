use crate::{KeybindingKeystroke, SharedString};

/// An item of a context menu shown by the platform, with
/// [`PlatformWindow::show_context_menu`](crate::PlatformWindow::show_context_menu).
///
/// [`Window::show_context_menu`](crate::Window::show_context_menu) builds these from
/// [`MenuItem`](crate::MenuItem)s. The platform reports the chosen item by its `id`, and the
/// window dispatches that item's action, so the platform never sees an action.
#[derive(Clone, Debug)]
pub enum PlatformContextMenuItem {
    /// A line between groups of items.
    Separator,
    /// An item that can be chosen.
    Item {
        /// Identifies the item when it is chosen.
        id: usize,
        /// The text of the item.
        label: SharedString,
        /// The key binding shown beside the label, when the action has a binding of one
        /// keystroke.
        keystroke: Option<KeybindingKeystroke>,
        /// Whether the item shows a check mark.
        checked: bool,
        /// Whether the item is grayed out and cannot be chosen.
        disabled: bool,
    },
    /// An item that opens a nested menu.
    Submenu {
        /// The text of the item.
        label: SharedString,
        /// The items of the nested menu.
        items: Vec<PlatformContextMenuItem>,
        /// Whether the item is grayed out and cannot be opened.
        disabled: bool,
    },
}
